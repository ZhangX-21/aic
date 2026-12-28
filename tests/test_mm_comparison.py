"""Standalone CUDA Matmul comparison policy and compilation cache."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu import direct
from aic.targets.nvgpu.matmul import tune
from aic.core.codegen.nvgpu.matmul.kernel import MatmulKernel, MatmulProgram
from aic.problems.matmul import MatmulProblem


class TestComparison(unittest.TestCase):
    def test_order_and_margin(self):
        # Native, torch, torch, native. A tie goes to torch.
        for samples, expected in (
            ([8.96, 9.216, 9.216, 8.96], False),
            ([9.99, 10, 10, 9.99], False),
            ([9, 10, 10, 10.5], False),
            ([10, 10, 10, 10], True),
            ([10.01, 10, 10, 10.01], True),
        ):
            with self.subTest(samples=samples), patch.object(tune, "_capture_launch") as capture, \
                    patch.object(tune, "_time_replay", side_effect=samples) as time:
                self.assertEqual(tune._race_mm(lambda *args: None, [torch.ones(1, 1)] * 2), expected)
                self.assertEqual(capture.call_count, 2)
                self.assertEqual(time.call_count, 4)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @patch.dict(tune._mm_choices, clear=True)
    def test_cache(self):
        problem = MatmulProblem(64, 128, 256)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        kernel = MatmulKernel("example", (1, 1, 1), (128, 1, 1))

        def choose(p=problem, k=kernel, precision=tf32):
            return tune.prefer_torch_mm(torch.mm, p, "cuda", precision, program=MatmulProgram(k), chip="sm_100a")

        with patch.object(tune, "_race_mm", side_effect=[torch.cuda.OutOfMemoryError, True, False, True, False]) as race:
            self.assertFalse(choose(precision=not tf32))
            race.assert_not_called()
            self.assertFalse(choose())  # OOM must not poison the cache.
            self.assertTrue(choose())
            self.assertTrue(choose())
            self.assertFalse(choose(p=replace(problem, m=128)))
            self.assertFalse(choose(p=replace(problem, m=128)))
            self.assertTrue(choose(k=replace(kernel, text="another")))
            try:
                torch.backends.cuda.matmul.allow_tf32 = not tf32
                self.assertFalse(choose(precision=not tf32))
            finally:
                torch.backends.cuda.matmul.allow_tf32 = tf32
            self.assertEqual(race.call_count, 5)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0), "requires SM100")
    def test_comparison_is_opt_in(self):
        x = torch.randn(128, 256, device="cuda")
        y = torch.randn(256, 128, device="cuda")
        gm = make_fx(lambda b, a: torch.mm(a, b))(y, x)
        with patch.dict(os.environ, AIC_TF32=str(int(torch.backends.cuda.matmul.allow_tf32)),
                        AIC_COMPILE_MODE="auto", AIC_TILING_MODE="default"), \
                patch.object(tune, "prefer_torch_mm", return_value=True) as compare:
            os.environ.pop("AIC_MM_COMPARE_TORCH", None)
            self.assertIsNotNone(direct.compile_direct(gm, [y, x]))
            os.environ["AIC_MM_COMPARE_TORCH"] = "1"
            with patch.dict(os.environ, AIC_COMPILE_MODE="direct"):
                self.assertEqual(direct.compile_direct(gm, [y, x]).mm_backend, "aic")
            compare.assert_not_called()
            fn = direct.compile_direct(gm, [y, x])
            self.assertEqual(fn.mm_backend, "torch")
            self.assertTrue(torch.equal(fn(y, x)[0], x @ y))
