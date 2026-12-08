from types import SimpleNamespace
import unittest

import torch
from torch import nn

from nanoquant_amd.inference import generate, perplexity


class Letters:
    eos_token_id = 0

    def __call__(self, text, **_):
        return SimpleNamespace(input_ids=torch.tensor([[ord(char) - 96 for char in text]]))

    def decode(self, tokens, **_):
        return ''.join(chr(token + 96) for token in tokens)


class SuccessorLM(nn.Module):
    """Deterministic local arithmetic logits for token-loop and scoring validation."""
    config = SimpleNamespace(max_position_embeddings=32)

    def forward(self, input_ids, past_key_values=None, use_cache=True, logits_to_keep=0):
        length = getattr(past_key_values, 'length', 0)
        cache = SimpleNamespace(length=length + input_ids.size(1),
                                key_cache=(torch.zeros(1, length + input_ids.size(1)),),
                                value_cache=(torch.zeros(1, length + input_ids.size(1)),))
        logits = nn.functional.one_hot(input_ids + 1, 30).float() * 12
        return SimpleNamespace(logits=logits[:, -logits_to_keep:], past_key_values=cache)


class GenerationTests(unittest.TestCase):
    def test_decode_reports_cache_and_stops(self):
        emitted = []
        result = generate(SuccessorLM(), Letters(), 'ab', device=torch.device('cpu'), max_new=5,
                          context=16, stop_sequences=('ef',), emit=emitted.append)
        self.assertEqual(result['text'], 'cd')
        self.assertEqual(result['stop'], 'stop_sequence')
        self.assertEqual(len(emitted), 4)
        self.assertEqual(result['kv_cache_bytes'], 40)

    def test_perplexity_scores_overlapping_windows_without_duplicate_targets(self):
        result = perplexity(SuccessorLM(), Letters(), 'abcdefgh', device=torch.device('cpu'), context=4, max_tokens=8)
        self.assertEqual(result['tokens_scored'], 7)
        self.assertGreaterEqual(result['perplexity'], 1.)
        self.assertLess(result['perplexity'], 1.01)


if __name__ == '__main__':
    unittest.main()
