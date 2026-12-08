import copy
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest

import torch
from torch import nn

from nanoquant_amd.backend import backend
from nanoquant_amd.block_checkpoint import read_block, write_block
from nanoquant_amd.reconstruction import (Interrupted, PackedLinear, Reconstruction, collect_diagonals,
                                         distill_scales, reconstruct_block)


def fixture(device):
    torch.manual_seed(947)
    model = nn.Sequential(nn.Linear(37, 55), nn.Tanh(), nn.Linear(55, 37)).to(device)
    samples = [torch.randn(1, 4, 37, generator=torch.Generator().manual_seed(i)).to(device)
               for i in range(4)]
    return model, samples


class BlockTests(unittest.TestCase):
    def exercise(self, device, executor=None):
        teacher, samples = fixture(device)
        model = copy.deepcopy(teacher)
        names = ('0', '2')
        stats = collect_diagonals({name: teacher.get_submodule(name) for name in names},
                                  samples, lambda value: teacher(value).square().mean())
        self.assertEqual(set(stats), set(names))
        self.assertGreater(float(stats['0'][0].sum()), 0.)
        with torch.no_grad():
            targets = [teacher(sample) for sample in samples]
        config = Reconstruction(bits=1., outer=8, inner=3, seed=313)
        metrics = reconstruct_block(model, names, samples, targets, stats['2'][1].to(device), stats,
                                    lambda block, value: block(value), config)
        for name in names:
            self.assertIsInstance(model.get_submodule(name), PackedLinear)
            self.assertEqual(len(metrics[name]['compensation_loss']), 1)
            self.assertEqual(len(metrics[name]['factor_refinement_loss']), 1)
            self.assertNotIn(name + '.weight', model.state_dict())
        kd = distill_scales(model, samples, model, teacher, epochs=1, seed=313)
        self.assertTrue(torch.tensor(kd).isfinite().all())
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'block.pt'
            write_block(checkpoint, model, names, 'fixture-seed-947', metrics)
            restored, _ = fixture('cpu')
            read_block(checkpoint, restored, names, 'fixture-seed-947', executor=executor, device=device)
            torch.testing.assert_close(restored(samples[0]), model(samples[0]), rtol=0.002, atol=0.002)
            fresh, _ = fixture('cpu')
            with self.assertRaisesRegex(ValueError, 'identity'):
                read_block(checkpoint, fresh, names, 'changed inputs')
        signal = Event()
        signal.set()
        candidate = copy.deepcopy(teacher)
        with self.assertRaises(Interrupted):
            reconstruct_block(candidate, names, samples, targets, stats['2'][1].to(device), stats,
                              lambda block, value: block(value), config, stop=signal)
        self.assertIsInstance(candidate[0], nn.Linear)

    def test_compensate_refine_distill_and_resume_cpu(self):
        self.exercise(torch.device('cpu'))

    @unittest.skipUnless(os.environ.get('NQ_TEST_GPU') == '1', 'set NQ_TEST_GPU=1 for live gfx1200')
    def test_compensate_refine_distill_and_resume_rocm_to_hip(self):
        gpu = backend('hip')
        self.exercise(gpu.device, gpu)
        torch.cuda.synchronize(gpu.device)


if __name__ == '__main__':
    unittest.main()
