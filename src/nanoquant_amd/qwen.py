"""Optional local dense Qwen3 input and standalone packed model artifacts."""
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tempfile
import time

import torch
from torch.nn import functional as F

from .block_checkpoint import read_block, write_block
from .factors import atomic_torch_save
from .reconstruction import (PackedLinear, Reconstruction, check_stop, collect_diagonals,
                             distill_scales, reconstruct_block)
from .resources import check_capacity, estimate, inventory, peak_rss_bytes


UPSTREAM = 'a9e0a430881ff80d83b622c3129e330dc33c04f5'
MODEL_FORMAT = 'nanoquant-amd/qwen3-model/1'
PROJECTIONS = ('self_attn.q_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'self_attn.k_proj',
               'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


def _hf():
    try:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise ValueError('The local Qwen pipeline requires the approved Transformers 4.51.3 dependency set') from error
    return AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _block_file(directory: Path, index: int) -> Path:
    return directory / 'blocks' / f'{index:03d}.pt'


def _valid_pilot(config):
    if (config.model_type, config.hidden_size, config.intermediate_size, config.num_hidden_layers) != ('qwen3', 1024, 3072, 28):
        raise ValueError('Only the Qwen3-0.6B-Base architecture is currently admitted for model compression')


def baseline(path, device):
    auto_config, loader, tokenizer = _hf()
    config = auto_config.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    _valid_pilot(config)
    model = loader.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                                 config=config, torch_dtype=torch.bfloat16, attn_implementation='eager')
    model.requires_grad_(False).eval().to(device)
    return model, tokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def _calibration_samples(corpus: Path, tokenizer, count, length):
    with corpus.open('rb') as source:
        data = source.read(4 * 1024**2 + 1)
    if len(data) > 4 * 1024**2:
        raise ValueError('Supply a reviewed local calibration corpus of at most 4 MiB')
    tokens = tokenizer(data.decode('utf-8'), add_special_tokens=False).input_ids
    if len(tokens) < count * length:
        raise ValueError(f'Calibration needs at least {count * length} tokens; found {len(tokens)}')
    return [torch.tensor([tokens[offset:offset + length]], dtype=torch.long)
            for offset in range(0, count * length, length)]


def _block_metadata(model, length, device):
    p = torch.arange(length, device=device)
    mask = torch.full((1, 1, length, length), torch.finfo(torch.bfloat16).min,
                      dtype=torch.bfloat16, device=device).triu(1)
    sample = torch.empty((1, length, model.config.hidden_size), dtype=torch.bfloat16, device=device)
    return {'attention_mask': mask, 'position_ids': p[None], 'cache_position': p,
            'position_embeddings': model.model.rotary_emb(sample, p[None]), 'use_cache': False}


def _atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.manifest-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2)
            stream.write('\n')
            stream.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def compress(source, corpus, directory, executor, *, samples, tokens, config: Reconstruction, kd_epochs,
             backing, notify=print, stop=None, streamed_source=False):
    check_stop(stop)
    source, directory = source.resolve(strict=True), directory.resolve()
    if directory.is_relative_to(source) or source.is_relative_to(directory):
        raise ValueError('Use separate source-weight and compressed-artifact directories')
    if directory.exists() and (directory / 'manifest.json').exists():
        raise ValueError('The output already contains a sealed model')
    if executor.name not in ('cpu-reference', 'torch-rocm-reference'):
        raise ValueError('Compression requires the differentiable CPU or ROCm backend')
    if not 1 <= config.bits <= 2 or not 1 <= samples <= 128 or not 2 <= tokens <= 2048:
        raise ValueError('Use a 1- to 2-bit target and bounded calibration')
    device = executor.device
    options = asdict(config)
    candidates = sorted(source.glob('*.safetensors'))
    if not candidates:
        raise ValueError('Approved local original Safetensors weights are required')
    volume = next(parent for parent in (directory, *directory.parents) if parent.exists())
    facts = inventory(volume, backing, gpu=device.type == 'cuda')
    requirements = estimate('qwen3-0.6b-base', samples, tokens, kd=bool(kd_epochs))
    if reasons := check_capacity(facts, requirements, gpu=device.type == 'cuda'):
        raise ValueError('Compression admission failed: ' + '; '.join(reasons))
    directory.mkdir(parents=True, exist_ok=True)
    work = directory / 'work'
    work.mkdir(exist_ok=True)
    identity = {'upstream': UPSTREAM, 'weights': {file.name: _digest(file) for file in candidates},
                'config': _digest(source / 'config.json'), 'corpus': _digest(corpus), 'backend': executor.name,
                'options': options, 'samples': samples, 'tokens': tokens, 'kd_epochs': kd_epochs,
                'tokenizers': {file.name: _digest(file) for file in sorted(source.glob('tokenizer*')) if file.is_file()}}
    identity['projection_order'] = PROJECTIONS
    if streamed_source:
        identity['streamed_source'] = True
    revision = source / 'revision.txt'
    if revision.is_file():
        identity['model_revision'] = revision.read_text().strip()
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    journal = work / 'run.json'
    if journal.exists() and json.loads(journal.read_text())['key'] != key:
        raise ValueError('Resume requires the same model, calibration, backend and optimization settings')
    _atomic_json(journal, {'key': key, **identity})
    started = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    if streamed_source:
        from .streamed import open_streamed

        model, tokenizer = open_streamed(source, device)
    else:
        model, tokenizer = baseline(source, device)
    batch = _calibration_samples(corpus, tokenizer, samples, tokens)
    count = len(model.model.layers)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    projections = {f'{i}.{name}': layer.get_submodule(name)
                   for i, layer in enumerate(model.model.layers) for name in PROJECTIONS}
    stats_file = work / 'diagonals.pt'
    cache = {id(sample): i for i, sample in enumerate(batch)}

    def loss_for(sample):
        tokens_gpu = sample.to(device)
        logits = model(input_ids=tokens_gpu, use_cache=False).logits
        if kd_epochs:
            atomic_torch_save(work / f'teacher-{cache[id(sample)]}.pt', {'logits': logits.detach().cpu()})
        return F.cross_entropy(logits[:, :-1, :].float().flatten(0, 1), tokens_gpu[:, 1:].flatten())

    if stats_file.exists():
        stats = torch.load(stats_file, map_location='cpu', weights_only=True)
    else:
        notify({'stage': 'calibration', 'samples': samples, 'tokens': tokens})
        model.enable_input_require_grads()
        try:
            stats = collect_diagonals(projections, batch, loss_for, stop=stop)
        finally:
            model.disable_input_require_grads()
        atomic_torch_save(stats_file, stats)
    projections.clear()
    check_stop(stop)

    with torch.no_grad():
        metadata = _block_metadata(model, tokens, device)
        original = [model.model.embed_tokens(item.to(device)).cpu() for item in batch]
    compressed = original.copy()
    model.cpu()

    def block_output(layer, hidden):
        return layer(hidden, **metadata)[0]

    fresh_blocks = 0
    work_seconds = 0.0
    for index, layer in enumerate(model.model.layers):
        check_stop(stop)
        block_started = time.monotonic()
        layer.to(device)
        path = _block_file(directory, index)
        with torch.no_grad():
            targets = [block_output(layer, item.to(device)).detach().cpu() for item in original]
        resumed = path.exists()
        if resumed:
            metrics = read_block(path, layer, PROJECTIONS, key, device=device)
        else:
            local = {name: stats[f'{index}.{name}'] for name in PROJECTIONS}
            metrics = reconstruct_block(layer, PROJECTIONS, [item.to(device) for item in compressed],
                                        [item.to(device) for item in targets], local['mlp.down_proj'][1].to(device),
                                        local, block_output, config, stop=stop,
                                        notify=lambda details: notify({'stage': 'projection', 'block': index + 1,
                                                                         'total_blocks': count, **details}))
            check_stop(stop)
            write_block(path, layer, PROJECTIONS, key, metrics)
        with torch.no_grad():
            compressed = [block_output(layer, item.to(device)).detach().cpu() for item in compressed]
        original = targets
        layer.cpu()
        denominator = sum(item.float().square().sum().item() for item in targets)
        numerator = sum((left.float() - right.float()).square().sum().item()
                        for left, right in zip(compressed, targets, strict=True))
        seconds = time.monotonic() - block_started
        if not resumed:
            fresh_blocks += 1
            work_seconds += seconds
        notify({'stage': 'block_checkpoint', 'number': index + 1, 'total': count, 'projections': metrics,
                'resumed': resumed, 'seconds': seconds, 'peak_rss_bytes': peak_rss_bytes(),
                'peak_gpu_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                'relative_block_output_l2': (numerator / max(denominator, 1e-20)) ** 0.5,
                'estimated_remaining_block_seconds': ((count - index - 1) * work_seconds / fresh_blocks
                                                      if fresh_blocks else None)})

    if kd_epochs:
        model.to(device)
        notify({'stage': 'model_refinement'})
        refinement = distill_scales(
            model, batch, lambda sample: model(input_ids=sample.to(device), use_cache=False).logits,
            lambda sample: torch.load(work / f'teacher-{cache[id(sample)]}.pt', map_location='cpu',
                                      weights_only=True, mmap=True)['logits'].to(device),
            epochs=kd_epochs, seed=config.seed, pad_id=tokenizer.pad_token_id, stop=stop,
        )
        scales = {}
        for name, layer in model.named_modules():
            if isinstance(layer, PackedLinear):
                for field in ('pre', 'mid', 'post'):
                    if (value := getattr(layer, field)) is not None:
                        scales[f'{name}.{field}'] = value.detach().cpu()
        atomic_torch_save(directory / 'distilled.pt', scales)
        model.cpu()
    else:
        refinement = []
    check_stop(stop)
    auxiliary = {name: value for name, value in model.state_dict().items() if not name.startswith('model.layers.')}
    atomic_torch_save(directory / 'auxiliary.pt', auxiliary)
    configuration = directory / 'config'
    model.config.save_pretrained(configuration)
    tokenizer.save_pretrained(configuration)
    paths = list(configuration.glob('*')) + [_block_file(directory, i) for i in range(count)]
    paths += [directory / 'auxiliary.pt']
    if kd_epochs:
        paths.append(directory / 'distilled.pt')
    files = {str(path.relative_to(directory)): path.stat().st_size for path in paths if path.is_file()}
    manifest = {'format': MODEL_FORMAT, 'key': key, 'identity': identity, 'blocks': count,
                'parameter_count': parameter_count, 'files': files, 'distilled': bool(kd_epochs),
                'digest_sha256': {name: _digest(directory / name) for name in files},
                'effective_artifact_bpw': 8 * sum(files.values()) / parameter_count,
                'elapsed_seconds': time.monotonic() - started, 'peak_rss_bytes': peak_rss_bytes(),
                'peak_allocated_vram_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                'model_refinement_loss': refinement}
    _atomic_json(directory / 'manifest.json', manifest)
    return manifest


def verify_artifact(directory: Path) -> dict:
    directory = directory.resolve(strict=True)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if not isinstance(manifest, dict) or manifest.get('format') != MODEL_FORMAT:
        raise ValueError('Expected a sealed NanoQuant-AMD packed model')
    listed, digests = manifest.get('files'), manifest.get('digest_sha256')
    count, params = manifest.get('blocks'), manifest.get('parameter_count')
    if (type(count) is not int or not 1 <= count <= 128 or type(params) is not int or params < 1
            or type(listed) is not dict or type(digests) is not dict or type(manifest.get('distilled')) is not bool):
        raise ValueError('Invalid artifact index or dimensions')
    required = {'auxiliary.pt', 'config/config.json', 'config/tokenizer.json', 'config/tokenizer_config.json'}
    required.update(f'blocks/{index:03d}.pt' for index in range(count))
    if manifest['distilled']:
        required.add('distilled.pt')
    if missing := required.difference(listed):
        raise ValueError(f'Artifact index omits {min(missing)}')
    if listed.keys() != digests.keys():
        raise ValueError('Artifact file and digest lists differ')
    for name, size in listed.items():
        location = (directory / name).resolve()
        if (not location.is_relative_to(directory) or not location.is_file() or location.stat().st_size != size
                or _digest(location) != digests[name]):
            raise ValueError(f'Model artifact integrity check failed: {name}')
    length = sum(listed.values()) + (directory / 'manifest.json').stat().st_size
    return {**manifest, 'sealed_bundle_bytes': length, 'sealed_bundle_bpw': 8 * length / params}


def artifact_breakdown(directory: Path, report: dict) -> dict:
    totals = {'packed_sign_bytes': 0, 'scale_and_bias_bytes': 0, 'retained_dense_bytes': 0,
              'archive_overhead_bytes': 0, 'configuration_and_manifest_bytes': (directory / 'manifest.json').stat().st_size}
    for name, size in report['files'].items():
        if not name.endswith('.pt'):
            totals['configuration_and_manifest_bytes'] += size
            continue
        values = torch.load(directory / name, mmap=True, map_location='cpu', weights_only=True)
        block = name.startswith('blocks/')
        if block:
            values = values['state']
        counted = set()
        payload = 0
        for key, value in values.items():
            storage = value.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in counted:
                continue
            counted.add(pointer)
            used = storage.nbytes()
            if block and key.endswith(('.v', '.u')):
                group = 'packed_sign_bytes'
            elif name == 'distilled.pt' or (block and key.endswith(('.pre', '.mid', '.post', '.bias'))):
                group = 'scale_and_bias_bytes'
            else:
                group = 'retained_dense_bytes'
            totals[group] += used
            payload += used
        totals['archive_overhead_bytes'] += size - payload
    return totals


def open_packed(directory: Path, executor):
    auto_config, loader, tokenizer = _hf()
    manifest = verify_artifact(directory)
    placement = directory / 'config'
    config = auto_config.from_pretrained(placement, local_files_only=True, trust_remote_code=False)
    _valid_pilot(config)
    if manifest['blocks'] != config.num_hidden_layers:
        raise ValueError('Incomplete model block manifest')
    # Initialize BF16 placeholders only on CPU. Each packed module replaces its placeholder before GPU placement.
    model = loader.from_config(config, torch_dtype=torch.bfloat16, attn_implementation='eager', trust_remote_code=False)
    for index, layer in enumerate(model.model.layers):
        read_block(_block_file(directory, index), layer, PROJECTIONS, manifest['key'], executor=executor)
    aux = torch.load(directory / 'auxiliary.pt', map_location='cpu', mmap=True, weights_only=True)
    incompatible = model.load_state_dict(aux, assign=True, strict=False)
    if incompatible.unexpected_keys or any(not name.startswith('model.layers.') for name in incompatible.missing_keys):
        raise ValueError('Missing or unexpected non-block model weights')
    if manifest['distilled']:
        scales = torch.load(directory / 'distilled.pt', map_location='cpu', mmap=True, weights_only=True)
        for name, tensor in scales.items():
            owner, _, field = name.rpartition('.')
            layer = model.get_submodule(owner)
            if not isinstance(layer, PackedLinear) or field not in {'pre', 'mid', 'post'}:
                raise ValueError('Invalid distilled scale key')
            prior = getattr(layer, field)
            if prior is None or tensor.shape != prior.shape or tensor.dtype != prior.dtype:
                raise ValueError('Distilled scale layout differs from the packed block')
            setattr(layer, field, tensor)
    model.tie_weights()
    model.requires_grad_(False).eval().to(executor.device)
    return model, tokenizer.from_pretrained(placement, local_files_only=True, trust_remote_code=False)
