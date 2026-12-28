"""Standalone native SM100 Matmul schedules and code generation."""

import os
import unittest
from unittest.mock import patch

import torch

from aic.problems.matmul import MatmulProblem
from aic.core.codegen.nvgpu.matmul.lowering import lower_schedule
from aic.sched.nvgpu.select import matmul_candidates
from aic.sched.nvgpu.target import NvidiaTarget
from aic.sched.select import MatmulOptions, select_matmul


class TestSm100Matmul(unittest.TestCase):
    def test_tf32_writer_owned_tmem(self):
        from aic.sched.nvgpu.sm100.matmul.single_cta import NARROW
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program

        opts = MatmulOptions(tf32=True, allow_workspace=True)
        for shape in ((1000, 1000, 1000), (1024, 1024, 2048), (1024, 1024, 1024),
                      (1000, 1024, 1024), (1024, 1152, 1024), (1001, 1028, 1024), (1024, 1028, 1024)):
            p = MatmulProblem(*shape)
            cfg = select_matmul(p, NvidiaTarget("sm_100a"), opts)
            kernel = emit_program(p, cfg).product.text
            fallback = emit_program(p, NARROW).product.text
            self.assertEqual(kernel.count("gpu.barrier"), 1)
            self.assertEqual(fallback.count("gpu.barrier"), 2)
            self.assertEqual(kernel.count("nvvm.tcgen05.dealloc"), 1)
            self.assertEqual(kernel.count("nvvm.barrier"), 2)
            self.assertLess(kernel.rindex("nvvm.barrier"), kernel.index("nvvm.tcgen05.dealloc"))

    def test_paired_tf32_tail_contract(self):
        from dataclasses import replace
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.core.errors import PolyUnsupported

        p = MatmulProblem(1000, 1000, 1000)
        cfg = select_matmul(p, NvidiaTarget("sm_100a"), MatmulOptions(tf32=True, allow_workspace=True))
        self.assertTrue(cfg.paired_cta)
        self.assertEqual((cfg.stages, cfg.k_group, cfg.producer_warp), (9, 2, 3))
        kernel = emit_program(p, cfg).product
        self.assertEqual(kernel.grid, (16, 8, 1))
        self.assertTrue(kernel.tensor_maps.paired)
        self.assertEqual(kernel.text.count("nvvm.cluster.arrive.relaxed"), 1)
        self.assertEqual(kernel.text.count("nvvm.cluster.arrive aligned"), 1)
        # Issue exactly one two-stage group before publishing the TMEM address.
        arrive = kernel.text.index("nvvm.cluster.arrive aligned")
        alloc = kernel.text.index("nvvm.tcgen05.alloc")
        wait = kernel.text.index("nvvm.cluster.wait")
        sync = kernel.text.index("gpu.barrier")
        self.assertLess(arrive, alloc)
        self.assertLess(alloc, wait)
        load = "nvvm.cp.async.bulk.tensor.shared.cluster.global"
        self.assertNotIn(load, kernel.text[:wait])
        self.assertEqual(kernel.text[wait:sync].count(load), 6)
        self.assertEqual(kernel.text.count(load), 32 * 3)
        self.assertLess(kernel.text.index("nvvm.tcgen05.dealloc"), kernel.text.index("nvvm.cluster.arrive.relaxed"))
        self.assertLess(kernel.text.rindex("nvvm.cluster.wait"), kernel.text.rindex("nvvm.cp.async.bulk.wait"))
        self.assertIn("multicast_mask", kernel.text)
        self.assertFalse(emit_program(p, replace(cfg, paired_cta=False)).product.tensor_maps.paired)
        with self.assertRaises(PolyUnsupported):
            emit_program(MatmulProblem(1024, 1028, 1024), cfg)
        with self.assertRaises(PolyUnsupported):
            emit_program(p, replace(cfg, parts=2))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
                         "requires SM100 or SM103")
    def test_paired_tf32_rows_and_columns(self):
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.targets.nvgpu.matmul.runtime import bind_program

        target = NvidiaTarget("sm_100a")
        p = MatmulProblem(1000, 1000, 1000)
        cfg = select_matmul(p, target, MatmulOptions(tf32=True, allow_workspace=True))
        run = bind_program(emit_program(p, cfg), target)
        x = torch.eye(1000, device="cuda", dtype=torch.float32)
        y = torch.arange(1000000, device="cuda").reshape(1000, 1000).remainder(1009).float()
        torch.testing.assert_close(run(x, y)[0], y, atol=0, rtol=0)

    def test_tf32_long_k_elected_issuers(self):
        from dataclasses import replace
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.core.errors import PolyUnsupported

        target = NvidiaTarget("sm_100a")
        opts = MatmulOptions(tf32=True, allow_workspace=True)
        p = MatmulProblem(1024, 1024, 2048)
        cfg = select_matmul(p, target, opts)
        self.assertTrue(cfg.elect_lane and cfg.paired_cta)
        self.assertEqual((cfg.stages, cfg.k_group, cfg.producer_warp), (14, 2, 3))
        kernel = emit_program(p, cfg).product
        self.assertEqual(kernel.grid, (16, 8, 1))
        self.assertTrue(kernel.tensor_maps.paired)
        self.assertEqual(kernel.text.count("nvvm.elect.sync"), 4)
        self.assertEqual(kernel.text.count("nvvm.cp.async.bulk.tensor.shared.cluster.global"), 128)
        for invalid in (replace(cfg, paired_cta=False), replace(cfg, elect_lane=False),
                        replace(cfg, producer_warp=1), replace(cfg, stages=15)):
            with self.assertRaises(PolyUnsupported):
                lower_schedule(p, invalid)
        for shape in ((1000, 1000, 1000), (1024, 1024, 1024)):
            other = MatmulProblem(*shape)
            self.assertFalse(select_matmul(other, target, opts).elect_lane)
            with self.assertRaises(PolyUnsupported):
                lower_schedule(other, cfg)

    def test_tf32_uneven_pipeline(self):
        from dataclasses import replace
        from aic.core.codegen.nvgpu.matmul.tcgen05.single_cta import _pipeline_groups
        from aic.core.errors import PolyUnsupported
        from aic.sched.nvgpu.sm100.matmul.single_cta import LONG_K

        cfg = replace(LONG_K, producer_warp=3, leading_empty_stages=1)
        p = MatmulProblem(1024, 1024, 2048)
        lower_schedule(p, cfg)
        groups = list(_pipeline_groups(2048, 9, 3, cfg.leading_empty_stages))
        self.assertEqual([len(r) for _, _, r in groups], [2] + [3] * 20 + [2])
        self.assertEqual([9 * c + j - 1 for c, _, r in groups for j in r], list(range(64)))
        with self.assertRaises(PolyUnsupported):
            lower_schedule(MatmulProblem(1024, 1024, 1024), cfg)
        with self.assertRaises(PolyUnsupported):
            lower_schedule(p, replace(cfg, leading_empty_stages=3))
        groups = list(_pipeline_groups(1000, 9, 2))
        self.assertEqual([len(stages) for _, _, stages in groups], [2, 2, 2, 3] * 3 + [2, 2, 1])
        self.assertEqual([9 * c + i for c, _, stages in groups for i in stages], list(range(32)))

    def test_gemm_padding_inputs(self):
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program

        target = NvidiaTarget("sm_100a")
        for tf32 in (False, True):
            opts = MatmulOptions(tf32=tf32, allow_workspace=True)
            for n, lanes in ((1025, 1), (1026, 2)):
                p = MatmulProblem(1001, n, 1024)
                program = emit_program(p, select_matmul(p, target, opts))
                pad = program.padding
                self.assertEqual(pad.packed_inputs, (1,))
                self.assertEqual(pad.pack.grid, (p.k, 1, 1))
                self.assertIn(f"vector<{lanes}xf32>", pad.pack.text)
                self.assertEqual(pad.shapes[0], p.buffer_shapes[0])
        p = MatmulProblem(1000, 1000, 1000)
        opts = MatmulOptions(allow_workspace=True)
        self.assertIsNone(emit_program(p, select_matmul(p, target, opts)).padding)
        padded = next(c for c in matmul_candidates(p, target, opts) if c.parts == 7 and c.pad_inputs)
        pad = emit_program(p, padded).padding
        self.assertEqual(pad.packed_inputs, (0, 1))
        self.assertIn("vector<4xf32>", pad.pack.text)

    def test_fp32_stage_a_ahead(self):
        from dataclasses import replace
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.core.errors import PolyUnsupported

        target = NvidiaTarget("sm_100a")
        opts = MatmulOptions(allow_workspace=True)
        for n, k, ahead in ((1024, 512, 2), (1152, 1024, 3), (1028, 1024, 0)):
            p = MatmulProblem(1024, n, k)
            cfg = select_matmul(p, target, opts)
            self.assertEqual(cfg.stage_a_ahead, ahead)
            if not ahead:
                continue
            self.assertIn("nvgpu.device_async_wait", emit_program(p, cfg).product.text)
            for invalid in (replace(cfg, fragment_prefetch=True), replace(cfg, async_b=False),
                            replace(cfg, stage_a_ahead=cfg.tile[2] + 1), replace(cfg, stage_a_ahead=-1)):
                with self.assertRaises(PolyUnsupported):
                    lower_schedule(p, invalid)

    def test_fp32_fragment_prefetch(self):
        from dataclasses import replace
        from aic.core.errors import PolyUnsupported

        target = NvidiaTarget("sm_100a")
        options = MatmulOptions(allow_workspace=True)
        p = MatmulProblem(1024, 1024, 1024)
        cfg = select_matmul(p, target, options)
        self.assertTrue(cfg.fragment_prefetch)
        self.assertIn(replace(cfg, fragment_prefetch=False), list(matmul_candidates(p, target, options))[:4])
        _, plan = lower_schedule(p, cfg)
        self.assertTrue(plan.geometry.pipeline.fragment_prefetch)
        for invalid in (replace(cfg, async_b=False), replace(cfg, paired_rows=False)):
            with self.assertRaises(PolyUnsupported):
                lower_schedule(p, invalid)
        for shape in ((1024, 1024, 2048), (1024, 1152, 1024), (1024, 1028, 1024)):
            self.assertFalse(select_matmul(MatmulProblem(*shape), target, options).fragment_prefetch)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
                         "requires SM100 or SM103")
    def test_fp32_fragment_order(self):
        from dataclasses import replace
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.targets.nvgpu.matmul.runtime import bind_program

        target = NvidiaTarget("sm_100a")
        for m, n, k in ((1024, 1024, 1024), (1000, 1000, 1000)):
            p = MatmulProblem(m, n, k)
            cfg = select_matmul(p, target, MatmulOptions(allow_workspace=True))
            if k == 1000:
                opts = MatmulOptions(allow_workspace=True)
                cfg = next(c for c in matmul_candidates(p, target, opts) if c.parts == 7 and c.pad_inputs)
            self.assertTrue(cfg.fragment_prefetch)
            a, b = (torch.randn(*shape, device="cuda") for shape in p.buffer_shapes[:2])
            current = bind_program(emit_program(p, cfg), target, None)
            baseline = bind_program(emit_program(p, replace(cfg, fragment_prefetch=False)), target, None)
            self.assertTrue(torch.equal(current(a, b)[0], baseline(a, b)[0]))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
                         "requires SM100 or SM103")
    def test_mma_copy_and_stage_reuse(self):
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.targets.nvgpu.matmul.runtime import bind_program
        from aic.sched.nvgpu.common.schedule import MmaSyncSchedule

        target = NvidiaTarget("sm_100a")
        problem = MatmulProblem(256, 384, 1024)
        # Integer inputs keep the reference exact for all TF32 rounding and accumulation orders.
        a, b = (torch.randint(-4, 5, shape, device="cuda").float() for shape in problem.buffer_shapes[:2])
        reference = a @ b
        for options in (dict(frag_pipe=True), dict(rtstride=True, map2="b"),
                        dict(stages=3, multistage=True, asmcp=True),
                        dict(stages=3, multistage=True, bar_group=0),
                        dict(stages=3, multistage=True, mbar=True)):
            with self.subTest(options=options):
                schedule = MmaSyncSchedule((64, 64, 32, 2, 2), options)
                run = bind_program(emit_program(problem, schedule, target=target), target)
                torch.testing.assert_close(run(a, b)[0], reference, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
                         "requires SM100 or SM103")
    def test_tf32_half_rows(self):
        from dataclasses import replace
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.targets.nvgpu.matmul.runtime import bind_program
        from aic.core.errors import PolyUnsupported

        target = NvidiaTarget("sm_100a")
        opts = MatmulOptions(tf32=True, allow_workspace=True)
        for k in (1024, 2048):
            p = MatmulProblem(64, 4096, k)
            cfg = select_matmul(p, target, opts)
            program = emit_program(p, cfg)
            self.assertEqual(program.product.tensor_maps.block_m, 64)
            self.assertEqual(program.product.grid, (32, 1, 4))
            with self.assertRaises(PolyUnsupported):
                emit_program(p, replace(cfg, parts=1))
            with self.assertRaises(PolyUnsupported):
                emit_program(MatmulProblem(65, 4096, k), cfg)
            run = bind_program(program, target)
            # Probe both ends of each K plane and every half-warp's output stripe.
            x = torch.zeros((64, k), device="cuda")
            rows = torch.arange(64, device="cuda")
            cols = (rows % 4) * (k // 4) + ((rows // 4) % 2) * (k // 4 - 8) + rows // 8
            x[rows, cols] = 1
            y = torch.arange(k * 4096, device="cuda").view(k, 4096).remainder(1009).float()
            torch.testing.assert_close(run(x, y)[0], y[cols], atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
                         "requires SM100 or SM103")
    def test_fp32_skinny_planes(self):
        from aic.core.codegen.nvgpu.matmul.compiler import emit_program
        from aic.targets.nvgpu.matmul.runtime import bind_program

        target = NvidiaTarget("sm_100a")
        opts = MatmulOptions(allow_workspace=True)
        for k in (1024, 2048):
            p = MatmulProblem(64, 4096, k)
            cfg = select_matmul(p, target, opts)
            self.assertEqual((cfg.parts, cfg.tile[:2]), (8, (64, 128)))
            with patch.dict(os.environ, AIC_MM_SLICED_K="0"):
                self.assertEqual(select_matmul(p, target, opts).parts, 1)
            run = bind_program(emit_program(p, cfg), target)
            x = torch.zeros((64, k), device="cuda")
            rows = torch.arange(64, device="cuda")
            cols = (rows % 8) * (k // 8) + ((rows // 8) % 2) * (k // 8 - 4) + rows // 16
            x[rows, cols] = 1
            y = torch.arange(k * 4096, device="cuda").view(k, 4096).remainder(1009).float()
            torch.testing.assert_close(run(x, y)[0], y[cols], atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
                         "requires SM100 or SM103")
    def test_standalone_dispatch(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        from aic.targets.nvgpu.direct import compile_direct

        x = torch.randn(1024, 2048, device="cuda")
        y = torch.randn(2048, 1024, device="cuda")
        inputs = (x, y)
        mm = make_fx(torch.mm)(*inputs)
        fused = make_fx(lambda a, b: torch.relu(a @ b))(*inputs)
        with patch.dict(os.environ, AIC_TF32="1"):
            self.assertIsNone(compile_direct(fused, inputs))
            run = compile_direct(mm, inputs)
            self.assertIsNotNone(run)
            ref = x.double() @ y.double()
            err = (run(x, y)[0].double() - ref).norm() / ref.norm()
            self.assertLess(err.item(), 1e-3)
