"""Portable wrappers around Samsung's pinned LB-ADMM and DBF implementations."""
import math

import torch
from torch.nn import functional as F

from ._upstream.admm_dbf import factorize_admm_dbf
from ._upstream.admm_nq import RHO_SCHEDULER_REGISTRY, factorize_admm_nanoquant
from .factors import FLOATS, Factors, pack, unpack


def binary_sign(values: torch.Tensor) -> torch.Tensor:
    return torch.where(values < 0, -1, 1)


def binary_ste(values: torch.Tensor) -> torch.Tensor:
    return values + (binary_sign(values).to(values.dtype) - values).detach()


def select_rank(inputs: int, outputs: int, bits: float, *, mid_scale: bool = False) -> int:
    """Pinned calculate_ranks budget rule, including its floor and multiple of 32."""
    if min(inputs, outputs) < 1 or not math.isfinite(bits) or bits <= 0:
        raise ValueError('Invalid dimensions or bit budget')
    width = inputs + outputs
    rank = (inputs * outputs * bits - 16 * width) / (width + (16 if mid_scale else 0))
    return min(min(inputs, outputs), max(32, int(rank) // 32 * 32))


class OnlineDiagonal:
    """Forward activations and scaled backward gradients use separate instances."""

    def __init__(self, width: int):
        self.diagonal = torch.zeros(width, dtype=torch.float32)
        self.maximum = None
        self.samples = 0

    @torch.no_grad()
    def update(self, values: torch.Tensor, *, gradient: bool = False) -> None:
        rows = values.detach().reshape(-1, values.shape[-1]).float()
        if rows.shape[-1] != self.diagonal.numel() or rows.shape[0] == 0:
            raise ValueError('Calibration observations must match the nonempty feature width')
        if gradient:
            rows = rows * 1e6
        norms = rows.norm(dim=1)
        threshold = norms.topk(max(1, int(norms.numel() * 0.001))).values[-1].item()
        previous = self.maximum
        self.maximum = threshold if previous is None else max(previous, threshold)
        if previous is not None and threshold > previous:
            self.diagonal.mul_((threshold / (previous + 1e-8)) ** 2)
        scales = (self.maximum / (norms + 1e-8)).clamp(max=1.0)
        update = (rows * scales[:, None]).square().mean(dim=0)
        self.diagonal.add_((update / (1e6 if gradient else 1.0)).cpu())
        self.samples += 1

    def finish(self, shrinkage: float = 0.4) -> torch.Tensor:
        if not self.samples or not 0 <= shrinkage < 1:
            raise ValueError('Calibration requires observations and shrinkage in [0, 1)')
        return self.diagonal.lerp(self.diagonal.mean(), shrinkage)


def _packed_result(result: dict, bias: torch.Tensor | None, dtype: torch.dtype) -> Factors:
    def scale(name):
        value = result.get(name)
        return value.flatten().to(dtype).contiguous() if value is not None else None
    return Factors(pack(binary_sign(result['B'])), pack(binary_sign(result['A'].mT)),
                   scale('scale_pre'), scale('scale_post'), scale('scale_mid'),
                   bias.detach().to(dtype).contiguous() if bias is not None else None)


@torch.no_grad()
def fit_matrix(weight: torch.Tensor, i_norm: torch.Tensor, o_norm: torch.Tensor, *, rank: int, seed: int,
               outer: int, inner: int = 5, scheduler: str = 'linear', method: str = 'nanoquant',
               scale_dtype: torch.dtype = torch.bfloat16, bias: torch.Tensor | None = None,
               return_latent: bool = False):
    if (weight.ndim != 2 or not 0 < rank <= min(weight.shape) or outer < 1 or inner < 1
            or scheduler not in RHO_SCHEDULER_REGISTRY or method not in ('nanoquant', 'dbf')
            or scale_dtype not in FLOATS):
        raise ValueError('Invalid matrix configuration')
    if i_norm.shape != (weight.shape[1],) or o_norm.shape != (weight.shape[0],):
        raise ValueError('Calibration shapes do not match the matrix')
    if any(not torch.isfinite(value).all() for value in (weight, i_norm, o_norm)):
        raise ValueError('Weights and calibration must be finite')
    if (i_norm < 0).any() or (o_norm < 0).any():
        raise ValueError('Calibration diagonal entries must be nonnegative')
    device = weight.device
    gpu = [device.index] if device.type == 'cuda' else []
    if device.type not in ('cpu', 'cuda') or (gpu and not torch.version.hip):
        raise ValueError('Use CPU or a PyTorch ROCm device')
    use_transpose = weight.shape[0] < weight.shape[1]
    with torch.random.fork_rng(devices=gpu):
        torch.random.default_generator.manual_seed(seed)
        if gpu:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        arguments = (weight.float(), i_norm.float().to(device), o_norm.float().to(device), rank)
        if method == 'dbf':
            result = factorize_admm_dbf(*arguments, iters=outer, is_transpose=use_transpose)
        else:
            result = factorize_admm_nanoquant(*arguments, outer_iters=outer, inner_iters=inner,
                                             is_transpose=use_transpose, rho_scheduler=scheduler)
    if any(not value.isfinite().all() for value in result.values() if isinstance(value, torch.Tensor)):
        raise ValueError('The upstream optimizer produced a non-finite factor')
    if return_latent:
        return result
    return _packed_result(result, bias, scale_dtype)


def _reference_dot(value: torch.Tensor, words: torch.Tensor, width: int, rows: int) -> torch.Tensor:
    return torch.cat([F.linear(value, unpack(tile, width).to(value.dtype)) for tile in words.split(rows)], dim=-1)


def packed_reference(value: torch.Tensor, factors: Factors, *, rows: int = 128) -> torch.Tensor:
    if (value.ndim < 1 or value.shape[-1] != factors.inputs or value.device != factors.v.device
            or value.dtype not in FLOATS or rows < 1):
        raise ValueError('Activation and packed factors disagree')
    first = _reference_dot(value.float() * factors.pre.float(), factors.v, factors.inputs, rows)
    if factors.mid is not None:
        first = first * factors.mid.float()
    second = _reference_dot(first, factors.u, factors.rank, rows) * factors.post.float()
    if factors.bias is not None:
        second = second + factors.bias.float()
    return second.to(value.dtype)
