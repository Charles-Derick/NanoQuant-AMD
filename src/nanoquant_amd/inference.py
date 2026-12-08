import time

import torch
from torch.nn import functional as F


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate(model, tokenizer, prompt, *, device, max_new, context, temperature=0., seed=0,
             stop_sequences=(), stop=None, emit=lambda _: None):
    if not 1 <= max_new < context <= model.config.max_position_embeddings or temperature < 0:
        raise ValueError('Invalid context, new token limit, or temperature')
    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
    if not inputs.size(1) or inputs.size(1) + max_new > context:
        raise ValueError('The prompt and requested output exceed the context budget')
    rng = torch.Generator(device=device).manual_seed(seed)
    tokens = []
    past = None
    text = ''
    ended = 'length'
    sync(device)
    start = time.monotonic()
    first = None
    prefill = None
    prefill_tokens = inputs.size(1)
    for _ in range(max_new):
        if stop is not None and stop.is_set():
            ended = 'cancelled'
            break
        output = model(input_ids=inputs, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = output.past_key_values
        if prefill is None:
            sync(device)
            prefill = time.monotonic() - start
        logits = output.logits[:, -1].float()
        if temperature:
            chosen = torch.multinomial((logits / temperature).softmax(dim=-1), 1, generator=rng)
        else:
            chosen = logits.argmax(dim=-1, keepdim=True)
        token = int(chosen.item())
        if first is None:
            first = time.monotonic()
        if token == tokenizer.eos_token_id:
            ended = 'eos'
            break
        tokens.append(token)
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        endings = [position for word in stop_sequences if (position := text.find(word)) >= 0]
        if endings:
            text = text[:min(endings)]
            ended = 'stop_sequence'
            emit({'token': token, 'text': text})
            break
        emit({'token': token, 'text': text})
        inputs = chosen
    finish = time.monotonic()
    shapes = tuple(getattr(past, 'key_cache', ())) + tuple(getattr(past, 'value_cache', ()))
    cache_bytes = sum(tensor.numel() * tensor.element_size() for tensor in shapes if isinstance(tensor, torch.Tensor))
    return {'text': text, 'tokens': len(tokens), 'stop': ended, 'seconds': finish - start,
            'first_token_seconds': first - start if first is not None else None,
            'prefill_tokens': prefill_tokens, 'prefill_seconds': prefill,
            'prefill_tokens_per_second': prefill_tokens / prefill if prefill else None,
            'decode_tokens_per_second': (len(tokens) - 1) / (finish - first) if first is not None and len(tokens) > 1 else None,
            'kv_cache_bytes': cache_bytes}


@torch.inference_mode()
def perplexity(model, tokenizer, text, *, device, context, max_tokens, stop=None):
    if not 2 <= context <= model.config.max_position_embeddings or max_tokens < 2:
        raise ValueError('Invalid evaluation token or context limit')
    tokens = tokenizer(text, return_tensors='pt', add_special_tokens=False, verbose=False).input_ids[:, :max_tokens]
    if tokens.size(1) < 2:
        raise ValueError('Evaluation requires at least two tokens')
    total_loss = 0.
    count = 0
    for start in range(0, tokens.size(1) - 1, context - 1):
        if stop is not None and stop.is_set():
            from .reconstruction import Interrupted

            raise Interrupted('Evaluation stopped at a window boundary')
        block = tokens[:, start:start + context].to(device)
        logits = model(input_ids=block, use_cache=False).logits[:, :-1].float()
        labels = block[:, 1:]
        total_loss += F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction='sum').item()
        count += labels.numel()
    return {'perplexity': float(torch.exp(torch.tensor(total_loss / count, dtype=torch.float64))),
            'tokens_scored': count, 'context': context, 'loss_sum': total_loss}
