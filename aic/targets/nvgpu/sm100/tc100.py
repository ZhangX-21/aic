"""SM100 FP8 GEMM runtime and schedule binding."""
from aic.core.codegen.nvgpu.common.kernel import module
from aic.core.codegen.nvgpu.matmul.tcgen05.fp8 import gen_fp8_gemm_sm100
from aic.core.codegen.nvgpu.matmul.tcgen05.fp8_lowering import validate_fp8
from aic.core.implementations import implementations
from aic.targets.nvgpu.common.operators import match_fp8_gemm

from .fp8_runtime import fp8_operands


class Tc100Gemm:
    """Compiled sm_100 FP8 GEMM for fixed shapes: g = Tc100Gemm(M, N, K); g(a, b) with a (M, K) and b (N, K) float8_e4m3fn,
    bf16 result. With scaled="tensor" the call is g(a, b, scale_a, scale_b) with float32 scalar tensors, with scaled="row" scale_a is [M, 1] and
    scale_b is [1, N] float32, all on the device."""

    def __init__(self, M, N, K, BN=256, stages=4, scaled=False):
        from aic.targets.nvgpu.runtime import Launcher, PtxModule, compile_to_ptx

        name, text, self.grid, self.block, self.smem = gen_fp8_gemm_sm100(M, N, K, BN, stages, scaled=scaled)
        self.text = module([text])
        self.ptx = compile_to_ptx(self.text, "sm_100a", "ptx88")
        self.module = PtxModule(self.ptx)
        self.launcher = Launcher(self.module, name, self.grid, self.block, self.smem, 5 if scaled else 3, pdl=bool(scaled))
        self.shape, self.scaled = (M, N, K), scaled

    def __call__(self, a, b, scale_a=None, scale_b=None, out=None):
        args = fp8_operands(self, a, b, scale_a, scale_b, out)
        self.launcher(args)
        return args[2]


class Fp8GemmProgram:
    """Back end of a matched FP8 GEMM: the schedule comes from sched.nvgpu.sm100.matmul.fp8 (or AIC_FP8_SCHED, a program text), the kernel from
    gen_fp8_gemm_sm100, the PTX from gpu_rt on chip sm_100a."""

    def __init__(self, info, dump_dir=None):
        import os

        import torch

        from aic.sched.nvgpu.sm100.matmul.fp8 import fp8_schedule
        from aic.sched.nvgpu.target import require_supported_device

        require_supported_device()
        M, N, K = info["M"], info["N"], info["K"]
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        schedule, pairs = fp8_schedule(info, sms)
        validate_fp8(schedule, (M, N, K), info["scales"])
        self.sched = schedule.program
        bn, stages = schedule.tile[1], schedule.stages
        self.info = info
        if schedule.cta_group == 0:      # tiny shapes: one warp per 16 x 16 tile, no tensor memory
            from .fp8_mma import Fp8MmaGemm

            self.gemm = Fp8MmaGemm(M, N, K, scaled=info["scales"], tile=schedule.tile)
        elif schedule.cta_group == 2:      # persistent CTA pairs over the tiles: one pair per two SMs
            from .tc100_tma import Tc100Gemm2

            self.gemm = Tc100Gemm2(M, N, K, BN=bn, stages=stages, pairs=pairs, scaled=info["scales"])
        else:
            self.gemm = Tc100Gemm(M, N, K, BN=bn, stages=stages, scaled=info["scales"])
        if dump_dir:
            from aic.sched.nvgpu.sm100.matmul import fp8_cost

            lines = [f"{t:7.0f} TFLOP/s predicted  cta_group={g} bn={b_} stages={st_}  tiles={i['blocks']} k-tiles={i['ktiles']} "
                     f"traffic={i['traffic_bytes'] / 1e6:.0f} MB" for t, (g, b_, st_), i in (fp8_cost.rank_fp8_block(M, N, K) if info["scales"] == "block" else fp8_cost.rank_fp8(M, N, K))]
            open(os.path.join(dump_dir, "fp8_gemm.select.txt"), "w").write("\n".join(lines) + "\n")
            open(os.path.join(dump_dir, "fp8_gemm.sched.mlir"), "w").write(self.sched.to_text())
            open(os.path.join(dump_dir, "fp8_gemm.ptx"), "w").write(self.gemm.ptx)

    def __call__(self, *inputs):
        import torch

        if len(inputs) != 4 or any(not isinstance(t, torch.Tensor) or t.device != self.gemm.module.device
                                   or t.layout != torch.strided or t.is_neg() for t in inputs):
            raise ValueError("expected four FP8 GEMM inputs on the bound device")
        i = self.info
        a, b, sa, sb = (inputs[i[k]].contiguous() for k in ("a", "b", "sa", "sb"))
        if i["scales"] == "block":      # scale words in the layout of tcgen05.cp (packed views without extra launches)
            from .tc100_tma import pack_scales

            if (sa.dtype != torch.uint8 or sb.dtype != torch.uint8
                    or sa.shape != (i["M"], i["K"] // 128) or sb.shape != (i["N"] // 128, i["K"] // 128)):
                raise ValueError("invalid FP8 block scale bytes")
            sa, sb = pack_scales(sa), pack_scales(sb, 128)
        return [self.gemm(a, b, sa, sb)]


@implementations.register("fp8_gemm", backend="nvgpu", route="kernel")
def bind_fp8_gemm(*, program, dump_dir):
    return Fp8GemmProgram(match_fp8_gemm(program), dump_dir)
