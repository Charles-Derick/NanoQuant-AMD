"""Compare native packed projections with a uniform FP16/BF16 dense reference."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from nanoquant_amd.backend import backend
from nanoquant_amd.factors import Factors, pack, unpack
from nanoquant_amd.reference import binary_sign, select_rank


def measure(fn, device, iterations):
    for _ in range(6):
        fn()
    if device.type == 'cpu':
        samples = []
        for _ in range(5):
            start = perf_counter()
            for _ in range(iterations):
                fn()
            samples.append(1000 * (perf_counter() - start) / iterations)
        return round(median(samples), 5)

    torch.cuda.synchronize(device)
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return round(median(samples), 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=15)
    parser.add_argument('--cpu-only', action='store_true', help='Measure the same packed CPU reference fixtures')
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('Iterations must be positive')
    native = None if args.cpu_only else backend('hip')
    reference = backend('cpu' if args.cpu_only else 'rocm')
    device = reference.device
    records = []
    context = torch.cuda.device(device) if native else nullcontext()
    with context, torch.inference_mode():
        for inputs, outputs in ((1024, 3072), (3072, 1024)):
            for bits in (1., 2.):
                rank = select_rank(inputs, outputs, bits)
                rng = torch.Generator().manual_seed(91)
                signs = lambda rows, cols: binary_sign(torch.randn(rows, cols, generator=rng))
                factors = Factors(pack(signs(rank, inputs)), pack(signs(outputs, rank)),
                                  torch.rand(inputs, generator=rng).bfloat16(),
                                  torch.rand(outputs, generator=rng).bfloat16() / rank**0.5)
                factors = factors.to(device)
                dense = ((unpack(factors.u, rank).float() * factors.post[:, None].float()) @
                         (unpack(factors.v, inputs).float() * factors.pre.float()))
                dense = dense.bfloat16()
                for batch in (1, 16, 64):
                    x = torch.randn(batch, inputs, generator=rng).to(device=device, dtype=torch.bfloat16)
                    record = {
                        'inputs': inputs, 'outputs': outputs, 'rank': rank, 'tokens': batch, 'target_bits': bits,
                        'packed_payload_bytes': factors.payload_bytes, 'dense_bf16_bytes': inputs * outputs * 2,
                        'effective_payload_bpw': round(factors.payload_bytes * 8 / (inputs * outputs), 5),
                    }
                    if native:
                        packed = native.linear(x, factors)
                        ref = reference.linear(x, factors)
                        record.update(
                            native_ms=measure(lambda: native.linear(x, factors), device, args.iterations),
                            torch_packed_reference_ms=measure(lambda: reference.linear(x, factors), device,
                                                              args.iterations),
                            dense_rocblas_ms=measure(lambda: F.linear(x, dense), device, args.iterations),
                            native_vs_reference_max_abs=float((packed.float() - ref.float()).abs().max()),
                        )
                    else:
                        record.update(
                            torch_packed_cpu_ms=measure(lambda: reference.linear(x, factors), device, args.iterations),
                            torch_dense_cpu_ms=measure(lambda: F.linear(x, dense), device, args.iterations),
                        )
                    records.append(record)
        if native:
            properties = torch.cuda.get_device_properties(device)
            hardware = {'device': properties.name, 'target': properties.gcnArchName, 'torch_hip': torch.version.hip}
        else:
            hardware = {'device': 'cpu', 'target': platform.machine(), 'torch_threads': torch.get_num_threads()}
        output = {**hardware, 'dtype': 'bfloat16', 'samples': 5, 'warmup': 6,
                  'iterations_per_sample': args.iterations,
                  'scope': 'single packed two-factor projection; weights and inputs already on device',
                  'records': records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
