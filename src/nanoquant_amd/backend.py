from dataclasses import dataclass
from pathlib import Path
import ctypes
import os

import torch

from .factors import FLOATS, Factors
from .reference import packed_reference


def rocm_device(index: int | None = None) -> torch.device:
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('PyTorch ROCm with AMD GPU access is required')
    matches = [i for i in range(torch.cuda.device_count())
               if torch.cuda.get_device_properties(i).gcnArchName.split(':')[0] == 'gfx1200']
    if index is None and len(matches) == 1:
        index = matches[0]
    if index not in matches:
        raise RuntimeError('Explicit gfx1200 device required; verify HSA_ENABLE_DXG_DETECTION=1')
    return torch.device('cuda', index)


@dataclass(frozen=True)
class ReferenceBackend:
    device: torch.device
    name: str

    def linear(self, value: torch.Tensor, factors: Factors) -> torch.Tensor:
        if value.device != self.device:
            raise ValueError(f'{self.name} expects input on {self.device}')
        return packed_reference(value, factors)


class HipBackend:
    """Two packed factor operations on the active PyTorch HIP stream."""

    name = 'hip-gfx1200'

    def __init__(self, device: torch.device, library: Path):
        if device.type != 'cuda' or device != rocm_device(device.index):
            raise ValueError('Native HIP backend requires an explicit gfx1200 device')
        self.device = device
        self.variant = os.environ.get('NQ_HIP_VARIANT', 'lds')
        if self.variant not in ('lds', 'wave32'):
            raise ValueError('NQ_HIP_VARIANT must be lds or wave32')
        self.launch_counts = {'decode_projections': 0, 'prefill_projections': 0, 'packed_factor_launches': 0}
        self.library = ctypes.CDLL(str(library.resolve(strict=True)))
        fn = self.library.nq_hip_linear
        fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p, ctypes.c_int]
        fn.restype = ctypes.c_int
        self.library.nq_hip_error.argtypes = [ctypes.c_int]
        self.library.nq_hip_error.restype = ctypes.c_char_p

    def linear(self, value: torch.Tensor, factors: Factors) -> torch.Tensor:
        if (value.ndim < 1 or value.dtype not in FLOATS or value.shape[-1] != factors.inputs
                or value.device != self.device or factors.v.device != self.device):
            raise ValueError('Activation, factor layout, or target device differs from the native ABI')
        if torch.is_grad_enabled() and (value.requires_grad or any(t.requires_grad for t in factors.tensors().values())):
            raise ValueError('Native HIP is inference-only; use the Torch reference for gradients')
        width = max(factors.inputs, factors.outputs, factors.rank)
        batch = value.numel() // factors.inputs
        if batch < 1 or batch > 65535 * 8 or width > 1_048_576:
            raise ValueError('Native launch dimensions exceed the supported bound')

        def ptr(tensor):
            return tensor.data_ptr() if tensor is not None else None

        with torch.cuda.device(self.device):
            x = value.contiguous()
            pre, post, mid, bias = (tensor.float() if tensor is not None else None
                                    for tensor in (factors.pre, factors.post, factors.mid, factors.bias))
            hidden = torch.empty((batch, factors.rank), dtype=torch.float32, device=self.device)
            output = torch.empty((*value.shape[:-1], factors.outputs), dtype=torch.float32, device=self.device)
            stream = torch.cuda.current_stream()
            code = self.library.nq_hip_linear(
                ptr(x), ptr(factors.v), ptr(factors.u), ptr(pre), ptr(mid), ptr(post), ptr(bias),
                ptr(hidden), ptr(output), batch, factors.inputs, factors.rank, factors.outputs,
                FLOATS.index(value.dtype), stream.cuda_stream, int(self.variant == 'wave32'),
            )
            if code:
                raise RuntimeError(f'HIP launch failed: {self.library.nq_hip_error(code).decode()}')
            phase = 'decode_projections' if batch == 1 else 'prefill_projections'
            self.launch_counts[phase] += 1
            self.launch_counts['packed_factor_launches'] += 2
            for tensor in (x, factors.v, factors.u, pre, mid, post, bias):
                if tensor is not None:
                    tensor.record_stream(stream)
            return output.to(value.dtype)


def backend(name: str, *, library: Path = Path('build/libnanoquant_amd.so'), index: int | None = None):
    if name == 'cpu':
        return ReferenceBackend(torch.device('cpu'), 'cpu-reference')
    if name == 'rocm':
        return ReferenceBackend(rocm_device(index), 'torch-rocm-reference')
    if name == 'hip':
        return HipBackend(rocm_device(index), library)
    raise ValueError('Choose cpu, rocm, or hip')
