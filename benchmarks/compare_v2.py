"""Compare packed backends on the same saved token sequence and final logits."""
import argparse
import json
from pathlib import Path

import torch


def compare(reference: dict, native: dict) -> dict:
    if not torch.equal(reference['token_ids'], native['token_ids']) or reference.keys() != native.keys():
        raise ValueError('Traces must have identical token IDs and stages')
    results = {}
    for key in reference.keys() - {'token_ids'}:
        first, second = reference[key], native[key]
        if first.shape != second.shape or not first.isfinite().all() or not second.isfinite().all():
            raise ValueError(f'Invalid trace tensors for {key}')
        diff = (first - second).double()
        rel_l2 = (diff.norm() / first.double().norm().clamp_min(1e-12)).item()
        results[key] = {'shape': list(first.shape), 'max_absolute': diff.abs().max().item(),
                        'mean_absolute': diff.abs().mean().item(), 'relative_l2': rel_l2}
    logits = results['last_logits']
    logits['top1_equal'] = bool(torch.equal(reference['last_logits'].argmax(-1), native['last_logits'].argmax(-1)))
    first10 = set(reference['last_logits'][0].topk(10).indices.tolist())
    second10 = set(native['last_logits'][0].topk(10).indices.tolist())
    logits['top10_overlap'] = len(first10 & second10)
    return {'input_token_ids': reference['token_ids'].tolist(), 'tensors': results,
            'passed_relative_l2_0.025': all(row['relative_l2'] <= 0.025 for row in results.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    first = torch.load(args.reference, weights_only=True, map_location='cpu')
    second = torch.load(args.native, weights_only=True, map_location='cpu')
    result = compare(first, second)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    return int(not result['passed_relative_l2_0.025'])


if __name__ == '__main__':
    raise SystemExit(main())
