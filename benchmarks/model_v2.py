"""Matched local baseline and packed model evaluation with verifiable traces."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from nanoquant_amd.backend import backend
from nanoquant_amd.inference import generate, perplexity, sync
from nanoquant_amd.qwen import baseline, open_packed
from nanoquant_amd.resources import peak_rss_bytes


PROMPTS = (
    'The tallest mountain on Earth is',
    ('Water circulates through rivers, oceans, and the atmosphere. ' * 12 +
     ' In the water cycle, the process that turns liquid water into vapor is called'),
    'def add(a, b):\n    ',
)
CHOICES = (
    ('arithmetic', 'Question: What is 4 + 3?\nAnswer:', (' 7', ' 8', ' 6', ' 5')),
    ('arithmetic', 'Question: What is 9 minus 5?\nAnswer:', (' 4', ' 3', ' 5', ' 6')),
    ('factual', 'The capital of France is', (' Paris', ' Rome', ' Berlin', ' Madrid')),
    ('factual', 'The chemical symbol for oxygen is', (' O', ' Fe', ' K', ' Au')),
    ('reasoning', 'Alice is taller than Bob. Bob is taller than Eve. The shortest is', (' Eve', ' Alice', ' Bob', ' Tom')),
    ('reasoning', 'A triangle has how many sides? Answer:', (' 3', ' 4', ' 5', ' 6')),
    ('coding', 'In Python, a function is defined with the keyword', (' def', ' class', ' for', ' while')),
    ('coding', 'Python reads the number of elements in a list with the built-in function', (' len', ' type', ' sum', ' abs')),
)


def ids(tokenizer, text, device):
    return tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.to(device)


@torch.inference_mode()
def choices(model, tokenizer, device):
    rows = []
    for category, prompt, options in CHOICES:
        prefix = ids(tokenizer, prompt, device).size(1)
        scores = []
        for option in options:
            tokens = ids(tokenizer, prompt + option, device)
            if tokens.size(1) <= prefix or not torch.equal(tokens[:, :prefix], ids(tokenizer, prompt, device)):
                raise RuntimeError(f'Tokenizer boundary changed for {category}: {option!r}')
            logits = model(input_ids=tokens, use_cache=False).logits[0, prefix-1:-1].float()
            score = -F.cross_entropy(logits, tokens[0, prefix:], reduction='mean').item()
            scores.append(score)
        selected = max(range(len(options)), key=scores.__getitem__)
        rows.append({'category': category, 'prompt': prompt, 'options': options,
                     'scores_mean_log_probability': scores, 'selected': selected, 'expected': 0})
    return rows


@torch.inference_mode()
def trace(model, tokenizer, device):
    saved = {}
    handles = []
    for index in (0, len(model.model.layers) - 1):
        key = f'layer_{index}_q'
        def capture(_m, _x, out, key=key):
            saved[key] = out.detach().float().cpu()
        handles.append(model.model.layers[index].self_attn.q_proj.register_forward_hook(capture))
    try:
        tokens = ids(tokenizer, PROMPTS[0], device)
        saved['token_ids'] = tokens.cpu()
        saved['last_logits'] = model(input_ids=tokens, use_cache=False).logits[:, -1].float().cpu()
    finally:
        for handle in handles:
            handle.remove()
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument('--source', type=Path)
    files.add_argument('--artifact', type=Path)
    parser.add_argument('--backend', choices=('rocm', 'hip'), required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-tokens', type=int, default=8192)
    parser.add_argument('--context', type=int, default=256)
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--streamed-source', action='store_true')
    args = parser.parse_args()
    if args.source and args.backend != 'rocm':
        parser.error('Dense model requires ROCm')
    runner = backend(args.backend)
    device = runner.device
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    if args.streamed_source:
        if not args.source:
            parser.error('--streamed-source requires --source')
        from nanoquant_amd.streamed import open_streamed

        model, tokenizer = open_streamed(args.source, device)
    else:
        model, tokenizer = (open_packed(args.artifact, runner) if args.artifact else baseline(args.source, device))
    sync(device)
    loading = time.monotonic() - started
    loaded_gpu = torch.cuda.memory_allocated(device)
    aux = {}
    if args.artifact:
        from nanoquant_amd.reconstruction import PackedLinear
        layers = [layer for layer in model.modules() if isinstance(layer, PackedLinear)]
        aux = {'packed_layers': len(layers),
               'packed_buffer_bytes': sum(layer.factors().payload_bytes for layer in layers),
               'retained_dense_projection_weights': sum(hasattr(layer, 'weight') for layer in layers)}
    generate(model, tokenizer, PROMPTS[0], device=device, max_new=3, context=args.context)
    metrics = []
    for prompt in PROMPTS:
        metrics.append({'prompt': prompt, **generate(model, tokenizer, prompt, device=device,
                        max_new=24, context=args.context, seed=42)})
    code = metrics[-1]['prompt'] + metrics[-1]['text']
    try:
        ast.parse(code)
        syntax = True
    except SyntaxError:
        syntax = False
    results = choices(model, tokenizer, device)
    text = args.corpus.read_text(encoding='utf-8')
    score = perplexity(model, tokenizer, text, device=device, context=args.context, max_tokens=args.max_tokens)
    if args.trace:
        torch.save(trace(model, tokenizer, device), args.trace)
    record = {'backend': runner.name, 'streamed_source': args.streamed_source, 'device': torch.cuda.get_device_name(device), 'gpu_arch': 'gfx1200',
              'load_seconds': loading, 'loaded_gpu_bytes': loaded_gpu, 'peak_rss_bytes': peak_rss_bytes(),
              'peak_gpu_bytes': torch.cuda.max_memory_allocated(device), 'corpus_sha256': hashlib.sha256(text.encode()).hexdigest(),
              'requested_eval_tokens': args.max_tokens, 'wikitext2': score, 'prompts': metrics, 'code_probe_parses': syntax,
              'choice_probes': results, 'choice_correct': sum(row['selected'] == row['expected'] for row in results),
              'native_launches': getattr(runner, 'launch_counts', None), **aux}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:record[k] for k in ('backend', 'load_seconds', 'peak_gpu_bytes', 'wikitext2', 'choice_correct', 'native_launches')}))


if __name__ == '__main__':
    main()
