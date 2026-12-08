from dataclasses import dataclass
from pathlib import Path
import os
import tempfile

import torch
from torch.nn import functional as F


FORMAT = 'nanoquant-amd/packed-layer/1'
FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def pack(signs: torch.Tensor) -> torch.Tensor:
    """Upstream checkpoint ordering: +1 -> 0, -1 -> 1, least-significant bit first."""
    if signs.ndim != 2 or signs.numel() == 0 or not ((signs == 1) | (signs == -1)).all():
        raise ValueError('Expected a nonempty matrix of -1 and +1')
    bits = (signs < 0).to(torch.int32)
    bits = F.pad(bits, (0, (-bits.shape[1]) % 32))
    shifts = torch.arange(32, dtype=torch.int32, device=bits.device)
    return (bits.reshape(bits.shape[0], -1, 32) << shifts).sum(-1, dtype=torch.int32)


def unpack(words: torch.Tensor, width: int) -> torch.Tensor:
    if (words.ndim != 2 or words.dtype != torch.int32 or width < 1
            or words.shape[1] != (width + 31) // 32):
        raise ValueError('Invalid packed word shape')
    shifts = torch.arange(32, device=words.device, dtype=torch.int32)
    bits = ((words.unsqueeze(-1) >> shifts) & 1).flatten(1)[:, :width]
    return (1 - 2 * bits).to(torch.int8)


@dataclass(frozen=True)
class Factors:
    v: torch.Tensor
    u: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    mid: torch.Tensor | None = None
    bias: torch.Tensor | None = None

    def __post_init__(self):
        rank = self.v.shape[0] if self.v.ndim == 2 else 0
        widths = [(self.pre, self.inputs), (self.post, self.outputs)]
        widths += [(value, size) for value, size in ((self.mid, rank), (self.bias, self.outputs)) if value is not None]
        if (min(rank, self.inputs, self.outputs) < 1 or self.v.shape != (rank, (self.inputs + 31) // 32)
                or self.u.shape != (self.outputs, (rank + 31) // 32)
                or any(value.dtype != torch.int32 or not value.is_contiguous() for value in (self.v, self.u))):
            raise ValueError('Inconsistent packed factor shapes')
        if any(value.dtype not in FLOATS or value.shape != (size,) for value, size in widths):
            raise ValueError('Inconsistent scale or bias shapes')
        if any(value.device != self.v.device or not value.is_contiguous() for value in self.tensors().values()):
            raise ValueError('Factor tensors must be contiguous on the same device')

    @property
    def inputs(self) -> int:
        return self.pre.numel()

    @property
    def outputs(self) -> int:
        return self.post.numel()

    @property
    def rank(self) -> int:
        return self.v.shape[0]

    @property
    def payload_bytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.tensors().values())

    def tensors(self) -> dict[str, torch.Tensor]:
        return {name: value for name, value in vars(self).items() if value is not None}

    def to(self, device) -> 'Factors':
        return Factors(**{name: value.to(device) for name, value in self.tensors().items()})


def from_upstream(state: dict, prefix: str) -> Factors:
    """Convert a single layer from the pinned upstream checkpoint without dense unpacking."""
    def get(name):
        return state[prefix + name]
    v_shape = tuple(int(value) for value in get('V_shape'))
    u_shape = tuple(int(value) for value in get('U_shape'))
    if len(v_shape) != 2 or len(u_shape) != 2 or v_shape[0] != u_shape[1]:
        raise ValueError('Inconsistent upstream factor shapes')
    optional = {}
    for upstream, local in (('scale_mid', 'mid'), ('bias', 'bias')):
        if prefix + upstream in state:
            optional[local] = get(upstream).flatten().contiguous()
    packed = Factors(get('V_packed').contiguous(), get('U_packed').contiguous(),
                     get('scale_pre').flatten().contiguous(), get('scale_post').flatten().contiguous(), **optional)
    if v_shape != (packed.rank, packed.inputs) or u_shape != (packed.outputs, packed.rank):
        raise ValueError('Upstream shapes and scale dimensions disagree')
    return packed


def save_layer(path: Path, factors: Factors, metadata: dict | None = None) -> None:
    """Publish a new versioned checkpoint atomically on the intended filesystem."""
    atomic_torch_save(path, {'format': FORMAT, 'factors': factors.to('cpu').tensors(), 'metadata': metadata or {}})


def atomic_torch_save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.layer-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_layer(path: Path) -> tuple[Factors, dict]:
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if not isinstance(state, dict) or state.get('format') != FORMAT:
        raise ValueError('Unsupported packed layer checkpoint version')
    return Factors(**state['factors']), state['metadata']
