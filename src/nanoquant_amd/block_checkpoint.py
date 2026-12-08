"""An atomic, complete block is the smallest resumable compression unit."""
from pathlib import Path

import torch
from torch import nn

from .factors import Factors, atomic_torch_save
from .reconstruction import PackedLinear


VERSION = 'nanoquant-amd/decoder-block/1'


def write_block(path: Path, block, names: tuple[str, ...], key: str, metrics: dict) -> None:
    if any(not isinstance(block.get_submodule(name), PackedLinear) for name in names):
        raise ValueError('Each selected projection must be packed before publishing the block')
    state = {name: tensor.detach().cpu() for name, tensor in block.state_dict().items()}
    atomic_torch_save(path, {'format': VERSION, 'key': key, 'names': names, 'state': state, 'metrics': metrics})


def read_block(path: Path, block, names: tuple[str, ...], key: str, *, executor=None, device=None) -> dict:
    payload = torch.load(path, mmap=True, map_location='cpu', weights_only=True)
    if (payload.get('format') != VERSION or payload.get('key') != key or tuple(payload.get('names', ())) != names):
        raise ValueError(f'Checkpoint identity or packed layer layout changed: {path.name}')
    state = payload['state']
    for name in names:
        layer = block.get_submodule(name)
        buffers = {field: state[f'{name}.{field}'] for field in ('v', 'u', 'pre', 'post', 'mid', 'bias')
                   if f'{name}.{field}' in state}
        factors = Factors(**buffers)
        if not isinstance(layer, nn.Linear) or (factors.inputs, factors.outputs) != (layer.in_features, layer.out_features):
            raise ValueError(f'Checkpoint projection {name!r} disagrees with the model')
        block.set_submodule(name, PackedLinear(factors, executor))
    block.load_state_dict(state, strict=True, assign=True)
    if device is not None:
        block.to(device)
    return payload['metrics']
