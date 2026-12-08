import argparse
import json
from pathlib import Path
import platform
import resource
import shutil

import torch

from .backend import rocm_device

PILOTS = {
    'qwen3-0.6b-base': (1_190_000_000, 3072, 1024, 151936),
    'qwen3-4b-base': (8_100_000_000, 9728, 2560, 151936),
}


def inventory(path: Path, backing: Path, *, gpu: bool = True) -> dict:
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in {'MemTotal', 'MemAvailable', 'SwapTotal'}:
            mem[key] = int(value.split()[0]) * 1024
    facts = {'kernel': platform.release(), 'wsl_ram_bytes': mem['MemTotal'],
             'ram_available_bytes': mem['MemAvailable'], 'swap_bytes': mem['SwapTotal'],
             'volume_available_bytes': shutil.disk_usage(path).free, 'backing_available_bytes': shutil.disk_usage(backing).free,
             'torch': torch.__version__, 'torch_hip': torch.version.hip}
    if gpu:
        device = rocm_device()
        p = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        facts.update(device=p.name, architecture=p.gcnArchName, vram_available_bytes=free, vram_total_bytes=total)
    return facts


def estimate(pilot: str, samples: int, tokens: int, *, kd: bool) -> dict:
    if samples < 1 or tokens < 2:
        raise ValueError('Require positive calibration samples of at least two tokens')
    weights, widest, hidden, vocab = PILOTS[pilot]
    gib = 1 << 30
    # Admission thresholds for this implementation, not observed peaks.
    fp32_admm = 16 * 4 * widest * hidden + 10 * 4 * hidden**2
    retained_teacher = samples * tokens * vocab * 2 if kd else 0
    largest_logits = tokens * vocab * 4
    activation_allowance = 64 * samples * tokens * hidden * 2
    return {'published_weight_bytes': weights, 'admm_fp32_allowance_bytes': fp32_admm,
            'teacher_logit_disk_bytes': retained_teacher, 'largest_fp32_logits_bytes': largest_logits,
            'calibration_allowance_bytes': activation_allowance,
            'minimum_host_bytes': 2 * weights + gib,
            'minimum_vram_bytes': weights + fp32_admm + largest_logits + activation_allowance + 2 * gib,
            'minimum_disk_bytes': 3 * weights + retained_teacher + gib}


def check_capacity(facts, requirements, *, gpu: bool = True):
    pairs = {'ram_available_bytes': 'minimum_host_bytes',
             'volume_available_bytes': 'minimum_disk_bytes', 'backing_available_bytes': 'minimum_disk_bytes'}
    if gpu:
        pairs['vram_available_bytes'] = 'minimum_vram_bytes'
    return [f'{source}={facts[source]} is below estimated {target}={requirements[target]}'
            for source, target in pairs.items() if facts[source] < requirements[target]]


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def main():
    parser = argparse.ArgumentParser(description='Inspect WSL memory, backing drive and AMD VRAM.')
    parser.add_argument('pilot', choices=sorted(PILOTS))
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--kd', action='store_true')
    parser.add_argument('--backing', type=Path, default=Path('/mnt/c'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    facts = inventory(Path.cwd(), args.backing)
    requirements = estimate(args.pilot, args.samples, args.tokens, kd=args.kd)
    problems = check_capacity(facts, requirements)
    text = json.dumps({'pilot': args.pilot, 'samples': args.samples, 'tokens': args.tokens,
                       'observed': facts, 'admission_estimate': requirements, 'blockers': problems}, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    print(text)
    return int(bool(problems))


if __name__ == '__main__':
    raise SystemExit(main())
