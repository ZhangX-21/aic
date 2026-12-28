"""Bind the warp-level FP8 matrix product."""
from aic.core.codegen.nvgpu.common.kernel import module
from aic.core.codegen.nvgpu.matmul.mma_sync.fp8 import gen_fp8_gemm_mma

from .fp8_runtime import fp8_operands


class Fp8MmaGemm:
    """g = Fp8MmaGemm(M, N, K, scaled); g(a, b[, scale_a, scale_b]) -> bf16 [M, N] (the same call as Tc100Gemm)."""

    def __init__(self, M, N, K, scaled=False, *, tile=(16, 16, 64)):
        from aic.targets.nvgpu.runtime import Launcher, PtxModule, compile_to_ptx

        name, text, self.grid, self.block, self.smem = gen_fp8_gemm_mma(M, N, K, scaled=scaled, tile=tile)
        self.text = module([text])
        self.ptx = compile_to_ptx(self.text, "sm_100a", "ptx88")
        self.module = PtxModule(self.ptx)
        self.launcher = Launcher(self.module, name, self.grid, self.block, self.smem, 5 if scaled else 3, pdl=True)
        self.alignment = tile[2] // 4
        self.shape, self.scaled = (M, N, K), scaled

    def __call__(self, a, b, scale_a=None, scale_b=None, out=None):
        args = fp8_operands(self, a, b, scale_a, scale_b, out, alignment=self.alignment, repair=True)
        self.launcher(args)
        return args[2]
