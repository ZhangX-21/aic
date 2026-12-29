"""Emit fixed AIC GEMM cases from the working checkout without launching kernels."""

import argparse
import json
import sys
from pathlib import Path


def cases():
    from aic.sched.nvgpu.common.schedule import MmaSyncSchedule, PersistentSchedule, SingleCtaSchedule

    yield "mma_sync", (1024, 1024, 1024), MmaSyncSchedule((64, 64, 32, 2, 2))
    yield "single", (1024, 1024, 1024), SingleCtaSchedule(64, 9, 3)
    yield "short_tail", (1001, 1028, 1060), SingleCtaSchedule(64, 9, 3)
    yield "wide", (2048, 2176, 2048), SingleCtaSchedule(256, 4, 1)
    yield "split_k", (64, 4096, 2048), SingleCtaSchedule(128, 4, 1, parts=4)
    yield "pair", (2048, 2048, 2048), PersistentSchedule(64, 4)


def snapshot(out, mlir_only):
    from aic.core.codegen.nvgpu.common.kernel import module
    from aic.core.codegen.nvgpu.matmul.compiler import emit_program
    from aic.targets.nvgpu.runtime import compile_to_ptx
    from aic.problems.matmul import MatmulProblem

    out.mkdir(parents=True, exist_ok=False)
    for label, shape, schedule in cases():
        program = emit_program(MatmulProblem(*shape), schedule)
        kernels = [program.product]
        if program.reduction:
            kernels.append(program.reduction)
        source = module([kernel.text for kernel in kernels])
        (out / f"{label}.mlir").write_text(source)
        launch = [{key: getattr(kernel, key) for key in ("grid", "block", "smem", "scalars", "split_k")}
                  for kernel in kernels]
        meta = dict(shape=shape, workspace=program.workspace, launch=launch)
        (out / f"{label}.json").write_text(json.dumps(meta, indent=2) + "\n")
        if not mlir_only:
            ptx = compile_to_ptx(source, "sm_100a", "ptx88")
            if program.product.tensor_maps:
                ptx = program.product.tensor_maps.patch(ptx, "aic_mm", 3)
            (out / f"{label}.ptx").write_text(ptx)
        print(label, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--mlir-only", action="store_true", help="Skip PTX compilation")
    args = parser.parse_args()
    if not Path("aic/core/codegen").is_dir():
        parser.error("Run from the AIC repository root")
    sys.path.insert(0, str(Path.cwd()))
    snapshot(args.output, args.mlir_only)
