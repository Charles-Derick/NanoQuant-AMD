"""Hardware-neutral calibration, block compensation, factor refinement and scale distillation."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Event

from math import ceil
import time

import torch
from torch import nn
from torch.nn import functional as F

from ._upstream.optimi import AdamW
from .factors import Factors
from .reference import OnlineDiagonal, _packed_result, binary_ste, fit_matrix, packed_reference, select_rank


class Interrupted(RuntimeError):
    """The caller may resume from its last completed block."""


def check_stop(stop: Event | None):
    if stop is not None and stop.is_set():
        raise Interrupted('Compression interrupted at a reconstruction boundary')


def collect_diagonals(modules: dict[str, nn.Linear], samples: Sequence,
                      loss_for: Callable, *, shrinkage=0.4, stop=None):
    """Use actual forward activations and loss gradients with the upstream online clipping rules."""
    stats = {name: (OnlineDiagonal(layer.in_features), OnlineDiagonal(layer.out_features))
             for name, layer in modules.items()}
    handles = []

    def observe(inputs, outputs):
        def capture(_layer, args, value):
            inputs.update(args[0])
            if value.requires_grad:
                value.register_hook(lambda gradient: outputs.update(gradient, gradient=True))
        return capture

    try:
        for name, layer in modules.items():
            handles.append(layer.register_forward_hook(observe(*stats[name])))
        for sample in samples:
            check_stop(stop)
            for layer in modules.values():
                layer.zero_grad(set_to_none=True)
            loss_for(sample).backward()
        return {name: tuple(diagonal.finish(shrinkage) for diagonal in values)
                for name, values in stats.items()}
    finally:
        for layer in modules.values():
            layer.zero_grad(set_to_none=True)
        for handle in handles:
            handle.remove()


class PackedLinear(nn.Module):
    def __init__(self, factors: Factors, executor=None):
        super().__init__()
        self.in_features = factors.inputs
        self.out_features = factors.outputs
        self.executor = executor
        for name in ('v', 'u', 'pre', 'post', 'mid', 'bias'):
            self.register_buffer(name, factors.tensors().get(name))

    def factors(self):
        return Factors(**{name: getattr(self, name) for name in ('v', 'u', 'pre', 'post', 'mid', 'bias')})

    def forward(self, value):
        factors = self.factors()
        if self.executor is not None:
            return self.executor.linear(value, factors)
        return packed_reference(value, factors)


class TrainableFactors(nn.Module):
    def __init__(self, result: dict, bias: torch.Tensor | None):
        super().__init__()
        self.v = nn.Parameter(result['B_latent'].contiguous())
        self.u = nn.Parameter(result['A_latent'].mT.contiguous())
        self.pre = nn.Parameter(result['scale_pre'].flatten().contiguous())
        self.post = nn.Parameter(result['scale_post'].flatten().contiguous())
        middle = result.get('scale_mid')
        self.mid = nn.Parameter(middle.flatten().contiguous()) if middle is not None else None
        self.bias = nn.Parameter(bias.detach().float().clone()) if bias is not None else None

    def forward(self, value):
        rank = F.linear(value.float() * self.pre, binary_ste(self.v))
        if self.mid is not None:
            rank = rank * self.mid
        output = F.linear(rank, binary_ste(self.u)) * self.post
        if self.bias is not None:
            output = output + self.bias
        return output.to(value.dtype)

    def harden(self, dtype):
        return PackedLinear(_packed_result({'A': self.u.detach().mT, 'B': self.v.detach(),
                                            'scale_pre': self.pre.detach(), 'scale_post': self.post.detach(),
                                            'scale_mid': self.mid.detach() if self.mid is not None else None},
                                           self.bias, dtype))


@dataclass(frozen=True)
class Reconstruction:
    bits: float
    outer: int
    inner: int = 5
    seed: int = 0
    compensate_epochs: int = 1
    refine_epochs: int = 1
    compensate_lr: float = 1e-4
    scale_lr: float = 1e-5
    binary_lr: float = 1e-5
    bias_lr: float = 1e-5


def _refine(groups, count, epochs, seed, objective, eta_min, stop, batch_size=1):
    if not epochs or not groups:
        return []
    optimizer = AdamW(groups, weight_decay=0, triton=False, foreach=False)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * ceil(count / batch_size), eta_min=eta_min)
    rng = torch.Generator().manual_seed(seed)
    report = []
    for _ in range(epochs):
        aggregate = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, index in enumerate(torch.randperm(count, generator=rng).tolist(), 1):
            check_stop(stop)
            loss = objective(index)
            (loss / batch_size).backward()
            if step % batch_size == 0 or step == count:
                optimizer.step()
                cosine.step()
                optimizer.zero_grad(set_to_none=True)
            aggregate += loss.detach().item()
        report.append(aggregate / count)
    for group in groups:
        for parameter in group['params']:
            parameter.grad = None
    return report


def reconstruct_block(block, names, inputs, targets, importance, stats, run, config: Reconstruction, *, stop=None, notify=None):
    """Consume one block and commit its linear replacements only to the in-memory candidate."""
    if not inputs or len(inputs) != len(targets):
        raise ValueError('Block reconstruction needs paired calibration inputs and teacher targets')
    metrics = {}
    block.requires_grad_(False)

    def objective(index):
        output = run(block, inputs[index])
        return ((output.float() - targets[index].float()).square() * importance).sum()

    for name in names:
        check_stop(stop)
        started = time.monotonic()
        layer = block.get_submodule(name)
        remaining = [sub.weight for sub in block.modules() if isinstance(sub, nn.Linear)]
        for parameter in remaining:
            parameter.requires_grad_(True)
        compensation = _refine([{'params': remaining, 'lr': config.compensate_lr}], len(inputs),
                               config.compensate_epochs, config.seed, objective, 1e-4 * config.compensate_lr, stop, batch_size=4)
        for parameter in remaining:
            parameter.requires_grad_(False)

        i_norm, o_norm = stats[name]
        rank = select_rank(layer.in_features, layer.out_features, config.bits)
        result = fit_matrix(layer.weight, i_norm, o_norm, rank=rank, seed=config.seed,
                            outer=config.outer, inner=config.inner, return_latent=True)
        if config.refine_epochs:
            latent = TrainableFactors(result, layer.bias)
            block.set_submodule(name, latent)
            groups = [{'params': [latent.u, latent.v], 'lr': config.binary_lr},
                      {'params': [value for value in (latent.pre, latent.mid, latent.post) if value is not None],
                       'lr': config.scale_lr}]
            if latent.bias is not None:
                groups.append({'params': [latent.bias], 'lr': config.bias_lr})
            refinement = _refine(groups, len(inputs), config.refine_epochs, config.seed,
                                 objective, 1e-4 * config.scale_lr, stop)
            packed = latent.harden(layer.weight.dtype)
        else:
            refinement = []
            packed = PackedLinear(_packed_result(result, layer.bias, layer.weight.dtype))
        block.set_submodule(name, packed)
        metrics[name] = {'rank': rank, 'bytes': packed.factors().payload_bytes,
                         'compensation_loss': compensation, 'factor_refinement_loss': refinement,
                         'seconds': time.monotonic() - started}
        if notify is not None:
            notify({'name': name, **metrics[name]})
    return metrics


def distill_scales(model, samples, student_logits, teacher_logits, *, epochs, lr=1e-5, seed=0, pad_id=None, stop=None):
    """Model-level scale refinement with the teacher-to-student objective used upstream."""
    if not samples or epochs < 1:
        raise ValueError('Scale distillation needs samples and at least one epoch')
    model.requires_grad_(False)
    scales = []
    for layer in model.modules():
        if isinstance(layer, PackedLinear):
            if layer.executor is not None:
                raise ValueError('Use the differentiable Torch reference for scale distillation')
            scales.extend(value for value in (layer.pre, layer.mid, layer.post) if value is not None)
    if not scales:
        raise ValueError('No packed scales to refine')

    def objective(index):
        tokens = samples[index]
        student = student_logits(tokens).float()
        with torch.no_grad():
            teacher = teacher_logits(tokens).float()
        log_prob = F.log_softmax(student, dim=-1)
        weighted = (teacher.softmax(dim=-1) * log_prob).masked_fill(student.isinf(), 0.)
        per_token = -weighted.sum(dim=-1)
        if pad_id is None:
            return per_token.mean()
        mask = (tokens != pad_id).to(per_token.device)
        return (per_token * mask).sum() / mask.sum().clamp(min=1)

    for scale in scales:
        scale.requires_grad_(True)
    try:
        return _refine([{'params': scales, 'lr': lr}], len(samples), epochs, seed, objective, 0., stop)
    finally:
        for scale in scales:
            scale.requires_grad_(False)
