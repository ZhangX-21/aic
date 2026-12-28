"""Schedule contracts and native Poly reduction coverage."""

import os
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.core.codegen.dtypes import float32, memref_type
from aic.core.codegen.nvgpu.reduction.compiler import emit_kernel, plan_reduction
from aic.core.dialects import arith, memref
from aic.core.codegen.nvgpu.reduction.lowering import lower_reduction
from aic.targets.nvgpu.program import GpuProgram
from aic.problems.reduction import ReductionOp, ReductionProblem
from aic.importer import import_fx
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.reduction import ReductionSchedule, reduction_schedule
from aic.sched.nvgpu.target import A100, NvidiaTarget


class PlanTest(unittest.TestCase):
    row = ReductionProblem((7, 1024), 1, ReductionOp.SUM, ("f32",), "f32")

    @patch.dict(os.environ, AIC_ROW_CHUNKS="2")
    def test_normalization(self):
        p = replace(self.row, normalize=True)
        plan = lower_reduction(p, reduction_schedule(p, 4), legal_width=4)
        self.assertEqual((plan.block, plan.iterations, plan.unrolled), ((128, 1, 1), 2, True))
        p = replace(p, shape=(7, 1025))
        plan = lower_reduction(p, reduction_schedule(p, 1), legal_width=1)
        self.assertEqual((plan.warps, plan.iterations, plan.unrolled), (16, 3, False))

    @patch.dict(os.environ, AIC_COL_SPLIT="4")
    def test_split_rounding(self):
        p = replace(self.row, shape=(2, 257, 16), axis=1)
        plan = lower_reduction(p, reduction_schedule(p, 4), legal_width=4)
        self.assertEqual((plan.grid, plan.row_groups, plan.rows_per_split), ((1, 3, 2), 64, 128))

    @patch.dict(os.environ)
    def test_target_column_splits(self):
        os.environ.pop("AIC_COL_SPLIT", None)
        problem = replace(self.row, axis=0, shape=(65536, 128))
        # The archived A100 profile is usable for arithmetic checks only.
        offline = Mock(spec=NvidiaTarget, profile=A100, is_sm100=False)
        self.assertEqual(reduction_schedule(problem, 4, offline).splits, 648)
        for chip in ("sm_100a", "sm_103a"):
            schedule = reduction_schedule(problem, 4, NvidiaTarget(chip))
            self.assertEqual(schedule.splits, 608)

    def test_uneven_partition_falls_back(self):
        p = replace(self.row, shape=(3, 65 * 512 * 4))
        schedule = reduction_schedule(p, 4, allow_split=True)
        self.assertEqual(schedule.splits, 1)
        lower_reduction(p, schedule, legal_width=4)

    def test_rejected(self):
        with self.assertRaises(TypeError):
            replace(self.row, operation="arith.addf")
        s = ReductionSchedule(2, 128)
        for p, schedule in [
            (self.row, replace(s, width=4)),
            (self.row, replace(s, threads=33)),
            (replace(self.row, accumulator_type="f16"), s),
            (replace(self.row, axis=0), ReductionSchedule(2, 256, 0)),
            (replace(self.row, axis=0, input_types=("bf16",)), ReductionSchedule(2, 256)),
            (replace(self.row, operation=ReductionOp.SOFTMAX, shape=(7, 32770)), s),
            (replace(self.row, operation=ReductionOp.SOFTMAX, shape=(7, 32768)), s),
            (replace(self.row, shape=(7, 0)), s),
        ]:
            with self.subTest(problem=p, schedule=schedule), self.assertRaises(PolyUnsupported):
                lower_reduction(p, schedule, legal_width=2)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ReductionTest(unittest.TestCase):
    def check(self, fn, x):
        prog = GpuProgram(*import_fx(make_fx(fn)(x), (x,), strided=True))
        torch.testing.assert_close(prog(x)[0], fn(x), rtol=1e-4, atol=3e-5)
        return prog.specs

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1", AIC_COL_SPLIT="4")
    def test_column(self):
        x = torch.linspace(-2, 1, 2 * 257 * 16, device="cuda").reshape(2, 257, 16)
        for fn in (lambda x: x.sum(-2), lambda x: x.amax(-2, keepdim=True)):
            self.assertEqual(self.check(fn, x)[-1].grid, (1, 3, 2))

    @patch.dict(os.environ, AIC_REDUCE="1")
    def test_row(self):
        x = torch.arange(7 * 67, device="cuda").reshape(7, 67).float() / 512
        for dtype in (torch.float16, torch.bfloat16):
            specs = self.check(lambda x: x.float().sum(-1), x.to(dtype))
            self.assertEqual(specs[-1].grid, (7, 1, 1))
        with patch.dict(os.environ, AIC_REDUCE="0"):
            self.assertNotEqual(self.check(lambda x: x.sum(-1), x)[-1].grid, (7, 1, 1))

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_SOFTMAX="1", AIC_VEC="1")
    def test_warp_and_block_collectives(self):
        for width in (31, 128, 129):
            x = torch.linspace(-1, 1, 3 * width, device="cuda").reshape(3, width)
            for fn, buffers in [(lambda x: x.sum(-1), 1), (lambda x: x.softmax(-1), 2)]:
                with self.subTest(width=width, buffers=buffers):
                    spec, = self.check(fn, x)
                    single = width != 129
                    self.assertEqual(spec.reduction_plan.scratch_buffers, 0 if single else buffers)
                    self.assertEqual("gpu.barrier" in spec.text, not single)

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_COL_SPLIT="1", AIC_VEC="1")
    def test_interleaved_columns(self):
        for width in (1, 3, 8, 16, 32, 64, 128, 133):
            with self.subTest(width=width):
                x = torch.arange(259 * width, device="cuda").reshape(259, width).float() % 17 - 9
                spec = self.check(lambda x: x.sum(0), x)[-1]
                self.assertEqual("gpu.shuffle" in spec.text, spec.reduction_plan.column_lanes < 32)

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1", AIC_ROW_CHUNKS="2", AIC_EPILOGUE="1")
    def test_normalization_tail(self):
        for width in (1024, 1025):
            x = torch.linspace(-1, 1, 3 * width, device="cuda").reshape(3, width)
            spec, = self.check(lambda x: x * torch.rsqrt((x * x).mean(-1, True) + 1e-5), x)
            self.assertTrue(spec.norm)
            self.assertEqual(spec.reduction_plan.unrolled, width == 1024)

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1", AIC_EPILOGUE="1")
    def test_split_row_keeps_fill(self):
        x = (torch.arange(3 * 131072, device="cuda") % 13 - 6).float().reshape(3, -1)
        fn = lambda x: x.sum(-1, keepdim=True)
        prog = GpuProgram(*import_fx(make_fx(fn)(x), (x,), strided=True))
        self.assertEqual(len(prog.specs), 2)
        self.assertEqual(prog.specs[-1].grid, (3, 2, 1))
        self.assertFalse(prog.specs[-1].folds_init)
        out = torch.empty_like(fn(x))
        for inp in (x, x + 1, -x):
            prog(inp, out=[out])
            torch.testing.assert_close(out, fn(inp), rtol=0, atol=0)
        mean, = self.check(lambda x: x.mean(-1), x)
        self.assertTrue(mean.epilogue)
        self.assertEqual(mean.grid[1], 1)

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1")
    def test_static_tail(self):
        for width in (1023, 1024, 1025, 1026, 1027):
            x = torch.arange(17 * width, device="cuda").reshape(17, width).float() % 31 - 15
            for fn in (lambda x: x.sum(-1), lambda x: x.amax(-1)):
                spec, = self.check(fn, x)
                self.assertTrue(spec.reduction_plan.static_fold)

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_COL_SPLIT="1")
    def test_column_fill_once(self):
        x = -torch.arange(1, 257 * 67 + 1, device="cuda").reshape(257, 67).float()
        for fn in (lambda x: x.amax(0), lambda x: x.sum(0)):
            spec, = self.check(fn, x)
            self.assertTrue(spec.folds_init)
            with patch.dict(os.environ, AIC_COL_SPLIT="4"):
                _, split = self.check(fn, x)
                self.assertFalse(split.folds_init)

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1", AIC_EPILOGUE="1")
    def test_register_normalization(self):
        os.environ.pop("AIC_ROW_CHUNKS", None)
        x = torch.linspace(-1, 1, 4096 * 1024, device="cuda").reshape(4096, 1024)
        spec, = self.check(lambda x: x * torch.rsqrt((x * x).mean(-1, True) + 1e-5), x)
        self.assertTrue(spec.norm)
        self.assertEqual((spec.reduction_plan.schedule.width, spec.block[0]), (1, 128))

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1")
    def test_small_rows_and_tall_columns(self):
        os.environ.pop("AIC_COL_SPLIT", None)
        for width in (65, 66, 67, 1024):
            x = torch.arange(7 * width, device="cuda").float().reshape(7, width) % 31 - 15
            spec, = self.check(lambda x: x.amax(-1), x)
            self.assertEqual(spec.block[0], 256 if width == 1024 else 32)
        x = torch.arange(262144 * 64, device="cuda").float().reshape(-1, 64) % 13 - 6
        _, spec = self.check(lambda x: x.sum(0), x)
        self.assertEqual((spec.reduction_plan.schedule.width, spec.grid[:2]), (1, (2, 512)))

    @patch.dict(os.environ, AIC_REDUCE="1", AIC_SOFTMAX="1", AIC_VEC="1")
    def test_wide_softmax(self):
        for width in (4092, 4096):
            x = torch.linspace(-10, 10, 5 * width, device="cuda").reshape(5, width)
            spec, = self.check(lambda x: x.softmax(-1), x)
            self.assertEqual(spec.block[0], 256)


class CompilerTest(unittest.TestCase):
    target = NvidiaTarget("sm_100a")
    problem = ReductionProblem((7, 1024), 1, ReductionOp.SUM, (float32,), float32)

    def test_plan_owns_collective(self):
        small = plan_reduction(self.problem, self.target, 4)
        large = plan_reduction(replace(self.problem, shape=(65536, 1024)), self.target, 4)
        self.assertTrue(small.compact)
        self.assertFalse(large.compact)

    def test_schedule_rejection_before_emission(self):
        with patch("aic.core.codegen.nvgpu.reduction.compiler.reduction_schedules",
                   return_value=[ReductionSchedule(4, 33), ReductionSchedule(2, 64)]):
            plan = plan_reduction(self.problem, self.target, 4)
        self.assertEqual(plan.schedule, ReductionSchedule(2, 64))
        with patch.dict(os.environ, AIC_COL_SPLIT="0"), self.assertRaisesRegex(PolyUnsupported, "positive split"):
            plan_reduction(replace(self.problem, axis=0), self.target, 4)
        with self.assertRaisesRegex(PolyUnsupported, "no legal reduction schedule"):
            plan_reduction(replace(self.problem, output_type="f16"), self.target, 4)

    def test_softmax_fixed_buffers(self):
        problem = replace(self.problem, operation=ReductionOp.SOFTMAX, shape=(4, 128))
        schedule = ReductionSchedule(4, 32)
        plan = lower_reduction(problem, schedule, legal_width=4)
        dense = memref_type(problem.shape, float32)
        self.assertTrue(emit_kernel(plan, "sm", [dense, dense]).text)
        with patch("aic.core.codegen.nvgpu.reduction.compiler.KernelBuilder") as builder:
            small = memref_type((1, 128), float32)
            strided = memref_type(problem.shape, float32, strides=(256, 1))
            for args in ([dense], [dense] * 3, [dense, small], [small, dense],
                         [dense, strided], [memref_type(problem.shape, "f16"), dense]):
                with self.subTest(args=args), self.assertRaisesRegex(PolyUnsupported, "two dense"):
                    emit_kernel(plan, "sm", args)
            builder.assert_not_called()
        with self.assertRaisesRegex(PolyUnsupported, "vector width"):
            lower_reduction(problem, schedule, legal_width=2)
        for types in ((), (float32, float32)):
            with self.assertRaisesRegex(PolyUnsupported, "one f32 input"):
                lower_reduction(replace(problem, input_types=types), schedule, legal_width=4)

    def test_emit_without_poly_statement(self):
        class Sum:
            def __init__(self, b, plan):
                self.b = b
                self.x, self.y = zip(b.args, b.arg_types)

            def load(self, point):
                return memref.load(self.b, self.x, point)

            def fold(self, accumulator, inputs):
                return arith.addf(self.b, accumulator, inputs, float32)

            def write(self, point, total):
                memref.store(self.b, total, self.y, point[:-1])

        p = replace(self.problem, shape=(3, 32))
        plan = plan_reduction(p, self.target, 1)
        kernel = emit_kernel(plan, "standalone_sum", [memref_type(p.shape, float32), memref_type(3, float32)], Sum)
        self.assertIn("gpu.shuffle", kernel.text)
        self.assertIn("memref.store", kernel.text)
        self.assertEqual(kernel.plan.grid, (3, 1, 1))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @patch.dict(os.environ, AIC_REDUCE="1", AIC_VEC="1")
    def test_resolve_target_and_overrides(self):
        os.environ.pop("AIC_CHIP", None)
        os.environ.pop("AIC_COL_SPLIT", None)
        x = torch.ones((65536, 128), device="cuda")
        ir = import_fx(make_fx(lambda x: x.sum(0))(x), (x,), strided=True)
        auto = GpuProgram(*ir)
        self.assertEqual(auto.specs[-1].reduction_plan.schedule.splits, 608)
        with patch.dict(os.environ, AIC_CHIP="sm_80"):
            with self.assertRaisesRegex(PolyUnsupported, "SM100"):
                GpuProgram(*ir)
            self.assertEqual(GpuProgram(*ir, chip="sm_100a").chip, "sm_100a")
