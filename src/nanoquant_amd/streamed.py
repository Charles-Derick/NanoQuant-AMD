"""Place original Qwen parameters by memory-mapping Safetensors one tensor at a time."""
from pathlib import Path

import torch
from torch import nn


def open_streamed(source: Path, device: torch.device):
    from safetensors import safe_open

    from .qwen import _hf, _valid_pilot

    auto_config, loader, tokenizer = _hf()
    config = auto_config.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    _valid_pilot(config)
    weights = source / 'model.safetensors'
    if not weights.is_file():
        raise ValueError('Streamed loading currently requires a single original Safetensors file')
    with torch.device('meta'):
        model = loader.from_config(config, torch_dtype=torch.bfloat16, attn_implementation='eager',
                                   trust_remote_code=False)
    params = dict(model.named_parameters(remove_duplicate=False))
    tied = {'lm_head.weight'} if config.tie_word_embeddings else set()
    with safe_open(weights, framework='pt', device='cpu') as mapped:
        names = set(mapped.keys())
        missing = params.keys() - names - tied
        unexpected = names - params.keys()
        if missing or unexpected:
            raise ValueError(f'Safetensors parameter index mismatch: {sorted(missing | unexpected)[:5]}')
        for name in sorted(names):
            if name in tied:
                raise ValueError('Expected tied embedding weights to be stored only once')
            path, _, leaf = name.rpartition('.')
            tensor = mapped.get_tensor(name)
            if tensor.dtype != torch.bfloat16 or tensor.shape != params[name].shape:
                raise ValueError(f'Unexpected source tensor layout: {name}')
            model.get_submodule(path).register_parameter(leaf, nn.Parameter(tensor.to(device), requires_grad=False))
    model.tie_weights()
    rotary = model.model.rotary_emb
    model.model.rotary_emb = type(rotary)(config, device=device)
    if any(value.is_meta for value in (*model.parameters(), *model.buffers())):
        raise ValueError('Model initialization left unallocated tensors')
    model.requires_grad_(False).eval()
    return model, tokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
