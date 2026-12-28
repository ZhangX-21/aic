"""Check that Poly and manual schedules use the shared Matmul emitter."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic import backend
from aic.targets.nvgpu.matmul import dispatch
from aic.sched.ir import matmul_fma, matmul_tc


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)), "requires Blackwell")
class TestPolyMatmul(unittest.TestCase):
    def check(self, fn, shapes, tf32, *, fused=False, schedule=None):
        args = [torch.randn(*s, device="cuda") for s in shapes]
        graph = make_fx(fn)(*args)
        specs = []
        compile_contraction = dispatch.compile_contraction

        def record(*args, **kwargs):
            spec = compile_contraction(*args, **kwargs)
            specs.append(spec)
            return spec

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "plan.mlir")
            if schedule:
                path.write_text(schedule.to_text())
            with patch.dict(os.environ, AIC_TF32=str(int(tf32)), AIC_SCHED=str(path) if schedule else "",
                            AIC_SMEM="1", AIC_EPILOGUE="1", AIC_COMPILE_MODE="poly", AIC_CHIP="sm_100a"), \
                    patch.object(backend, "_TARGET", None), \
                    patch.object(dispatch, "compile_contraction", side_effect=record) as emit:
                run = backend._compile(graph, args)
                self.assertIsNotNone(run)
                emit.assert_called_once()
                self.assertIsNotNone(specs[0])
                self.assertEqual(specs[0].epilogue, fused)
                result = run(*args)[0]
        ref = fn(*(x.double() for x in args))
        err = (result.double() - ref).norm() / ref.norm()
        self.assertLess(err.item(), 1e-3 if tf32 else 2e-5)

    def test_explicit_cpu_rejects_cuda_inputs(self):
        x = torch.randn(16, 16, device="cuda")
        graph = make_fx(torch.mm)(x, x)
        with patch.object(backend, "_TARGET", "cpu"):
            self.assertIsNone(backend._compile(graph, [x, x]))

    def test_bmm(self):
        self.check(torch.bmm, [(3, 128, 64), (3, 64, 128)], True)

    def test_mm(self):
        for tf32 in (False, True):
            with self.subTest(tf32=tf32):
                self.check(torch.mm, [(130, 64), (64, 132)], tf32)

    def test_writeback(self):
        for tf32 in (False, True):
            with self.subTest(tf32=tf32):
                self.check(lambda x, y, bias: torch.relu(x @ y + bias),
                           [(128, 64), (64, 128), (128,)], tf32, fused=True)

    def test_broadcast_writeback(self):
        for tf32 in (False, True):
            with self.subTest(tf32=tf32):
                self.check(lambda a, b, z, r, s: ((a @ b + z).relu() + r) * s,
                           [(128, 64), (64, 128), (1, 128), (128, 128), (128, 1)], tf32, fused=True)

    def test_autotune(self):
        with patch.dict(os.environ, AIC_TILING_MODE="autotune"):
            for tf32 in (False, True):
                with self.subTest(tf32=tf32):
                    self.check(torch.mm, [(128, 128), (128, 128)], tf32)

    def test_manual(self):
        for tf32, schedule in [(False, matmul_fma()), (True, matmul_tc())]:
            with self.subTest(tf32=tf32):
                self.check(torch.mm, [(128, 64), (64, 128)], tf32, schedule=schedule)

    def test_sm100(self):
        self.check(torch.mm, [(1024, 1024), (1024, 1024)], True)
