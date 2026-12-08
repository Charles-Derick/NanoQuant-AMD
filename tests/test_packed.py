import os
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from nanoquant_amd.backend import backend
from nanoquant_amd.factors import Factors, from_upstream, load_layer, pack, save_layer, unpack
from nanoquant_amd.reference import OnlineDiagonal, _packed_result, binary_sign, binary_ste, fit_matrix, select_rank


def synthetic(inputs, outputs, rank, *, middle=True, bias=True):
    rng = torch.Generator().manual_seed(135)
    v = binary_sign(torch.randn(rank, inputs, generator=rng))
    u = binary_sign(torch.randn(outputs, rank, generator=rng))
    pre = torch.rand(inputs, generator=rng)
    post = torch.rand(outputs, generator=rng) / rank**0.5
    mid = torch.rand(rank, generator=rng) if middle else None
    bias_value = torch.rand(outputs, generator=rng) if bias else None
    return Factors(pack(v), pack(u), pre, post, mid, bias_value)


def dense_result(value, factors):
    v = unpack(factors.v, factors.inputs).double() * factors.pre.double()
    if factors.mid is not None:
        v = v * factors.mid.double()[:, None]
    u = unpack(factors.u, factors.rank).double() * factors.post.double()[:, None]
    return F.linear(value.double(), u @ v, factors.bias.double() if factors.bias is not None else None).to(value.dtype)


class ReferenceTests(unittest.TestCase):
    def test_packing_preserves_order_sign_and_partial_word(self):
        signs = torch.ones(1, 35, dtype=torch.int8)
        signs[0, [0, 5, 31, 34]] = -1
        packed = pack(signs)
        self.assertEqual(packed.tolist(), [[-2147483615, 4]])
        torch.testing.assert_close(unpack(packed, 35), signs)

    def test_rank_and_gradient(self):
        self.assertEqual(select_rank(1024, 3072, 1.0), 736)
        self.assertEqual(select_rank(1024, 3072, 2.0), 1024)
        self.assertEqual(select_rank(7, 5, 0.5), 5)
        latent = torch.tensor([-1.2, 0.0, 0.3], requires_grad=True)
        binary_ste(latent).sum().backward()
        torch.testing.assert_close(latent.grad, torch.ones_like(latent))

    def test_calibration_and_regularization(self):
        stat = OnlineDiagonal(2)
        stat.update(torch.tensor([[1., 3.], [1., 3.]]))
        torch.testing.assert_close(stat.finish(0.4), torch.tensor([2.6, 7.4]))

    def test_checkpoint_and_upstream_conversion(self):
        factors = synthetic(37, 20, 15)
        metadata = {
            'blk.V_packed': factors.v, 'blk.V_shape': torch.tensor([15, 37]),
            'blk.U_packed': factors.u, 'blk.U_shape': torch.tensor([20, 15]),
            'blk.scale_pre': factors.pre[None], 'blk.scale_post': factors.post[None],
            'blk.scale_mid': factors.mid[None], 'blk.bias': factors.bias,
        }
        converted = from_upstream(metadata, 'blk.')
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'layer.pt'
            save_layer(artifact, converted, {'test': 'versioned'})
            restored, manifest = load_layer(artifact)
        self.assertEqual(manifest, {'test': 'versioned'})
        for name, value in factors.tensors().items():
            torch.testing.assert_close(value, restored.tensors()[name])

    def test_cpu_admm_is_reproducible_and_finite(self):
        cpu = backend('cpu')
        rng = torch.Generator().manual_seed(824)
        weight = torch.randn(23, 41, generator=rng) * 0.02
        diag_in, diag_out = torch.linspace(0.5, 1.5, 41), torch.linspace(0.75, 1.25, 23)
        options = {'rank': 15, 'seed': 131, 'outer': 16, 'inner': 5, 'scale_dtype': torch.float32}
        first = fit_matrix(weight, diag_in, diag_out, **options)
        repeat = fit_matrix(weight, diag_in, diag_out, **options)
        for name, value in first.tensors().items():
            torch.testing.assert_close(value, repeat.tensors()[name])
        predicted = cpu.linear(torch.eye(weight.shape[1]), first).mT
        self.assertLess(float((predicted - weight).norm() / weight.norm()), 1.0)
        torch.testing.assert_close(cpu.linear(torch.eye(41), first), dense_result(torch.eye(41), first))

    def test_dbf_preserves_middle_scale(self):
        weight = torch.randn(17, 31, generator=torch.Generator().manual_seed(41)) * 0.02
        factors = fit_matrix(weight, torch.ones(31), torch.ones(17), rank=13, seed=23, outer=8, method='dbf')
        self.assertEqual(factors.mid.shape, (13,))
        outputs = backend('cpu').linear(torch.eye(31), factors)
        self.assertTrue(outputs.isfinite().all())
        torch.testing.assert_close(outputs, dense_result(torch.eye(31), factors))

    @unittest.skipUnless(os.environ.get('NQ_TEST_GPU') == '1', 'set NQ_TEST_GPU=1 for live gfx1200')
    def test_live_backends_decode_prefill_and_bounds(self):
        rocm, native = backend('rocm'), backend('hip')
        self.assertEqual(native.device, rocm.device)
        stream = torch.cuda.Stream(device=native.device)
        for inputs, outputs, rank, batch in ((1, 1, 1, 1), (37, 20, 15, 3), (62, 19, 37, 9),
                                               (1024, 3072, 736, 1), (1024, 3072, 736, 16),
                                               (3072, 1024, 736, 7)):
            factors = synthetic(inputs, outputs, rank, middle=batch != 1, bias=inputs != 1)
            for dtype, tolerance in ((torch.float32, 0.0003), (torch.float16, 0.006), (torch.bfloat16, 0.04)):
                with self.subTest(inputs=inputs, outputs=outputs, batch=batch, dtype=dtype):
                    values = torch.randn(batch, inputs, generator=torch.Generator().manual_seed(19)).to(dtype)
                    expected = dense_result(values, factors)
                    with torch.cuda.stream(stream):
                        tensor = values.to(native.device)
                        gpu = factors.to(native.device)
                        result = native.linear(tensor, gpu)
                        reference = rocm.linear(tensor, gpu)
                    stream.synchronize()
                    torch.testing.assert_close(result.cpu(), expected, rtol=tolerance, atol=tolerance)
                    torch.testing.assert_close(reference.cpu(), expected, rtol=tolerance, atol=tolerance)

    @unittest.skipUnless(os.environ.get('NQ_TEST_GPU') == '1', 'set NQ_TEST_GPU=1 for live gfx1200')
    def test_live_rocm_admm_and_reference_gradient(self):
        rocm, native = backend('rocm'), backend('hip')
        weight = torch.randn(35, 61, generator=torch.Generator().manual_seed(913)).to(rocm.device) * 0.03
        options = {'rank': 24, 'seed': 12, 'outer': 12, 'inner': 5}
        factors = fit_matrix(weight, torch.ones(61), torch.ones(35), **options)
        self.assertEqual(factors.v.device, rocm.device)
        values = torch.randn(6, 61, device=rocm.device, requires_grad=True)
        prediction = rocm.linear(values, factors)
        prediction.square().mean().backward()
        self.assertTrue(values.grad.isfinite().all())
        with torch.no_grad():
            torch.testing.assert_close(native.linear(values, factors), prediction, atol=0.0003, rtol=0.0003)
        torch.cuda.synchronize(rocm.device)
        dense = rocm.linear(torch.eye(61, device=rocm.device), factors).mT
        self.assertLess(float((dense - weight).norm() / weight.norm()), 1.0)


if __name__ == '__main__':
    unittest.main()
