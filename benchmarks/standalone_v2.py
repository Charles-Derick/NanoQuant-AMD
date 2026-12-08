"""Block original-weight file access and compare offline greedy packed generation."""
import argparse
import json
import os
from pathlib import Path
import sys

from nanoquant_amd.backend import backend
from nanoquant_amd.inference import generate
from nanoquant_amd.qwen import open_packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--deny-source', type=Path, required=True)
    parser.add_argument('--backend', choices=('hip', 'rocm'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = args.deny_source.resolve(strict=True)

    def deny_original(event, paths):
        if event == 'open' and paths and isinstance(paths[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(paths[0])).resolve()
            if path.is_relative_to(source):
                raise PermissionError(f'Original model access blocked: {path.name}')

    sys.addaudithook(deny_original)
    try:
        (source / 'model.safetensors').open('rb').close()
    except PermissionError:
        pass
    else:
        raise RuntimeError('Original-weight access was not blocked')

    runner = backend(args.backend)
    model, tokenizer = open_packed(args.artifact, runner)
    prompts = (
        'The tallest mountain on Earth is',
        'Water circulates through rivers, oceans, and the atmosphere. ' * 12 + ' Water evaporates when',
    )
    cases = []
    for prompt in prompts:
        generated = []
        result = generate(model, tokenizer, prompt, device=runner.device, max_new=16, context=256,
                          emit=lambda event: generated.append(event['token']))
        if len(generated) < 2:
            raise RuntimeError('Offline generation must produce multiple tokens per prompt')
        cases.append({'prompt': prompt, 'generated_ids': generated, **result})
    output = {'blocked_original_weight_open': True, 'backend': runner.name,
              'launches': getattr(runner, 'launch_counts', None), 'cases': cases}
    args.out.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
