"""NVIDIA GPU kernel construction, synchronization and launch attributes."""

from aic.core.codegen.dtypes import int1, int32
from aic.core.codegen.gpu import GPUBuilder
from aic.core.codegen.nvgpu.common.memory import MemoryMixin
from aic.core.codegen.nvgpu.common.ptx import PtxMixin
from aic.core.codegen.nvgpu.common.registers import RegisterMixin
from aic.core.dialects import arith, builtin, gpu, llvm, nvvm
from aic.core.ir.builder import OpBuilder


class KernelBuilder(GPUBuilder, RegisterMixin, MemoryMixin, PtxMixin):
    """Extend the shared GPU builder with NVIDIA operations and kernel attributes."""

    def wait_parity(self, barrier, parity):
        """Poll the shared mbarrier until its requested phase completes."""
        def pending():
            ready = nvvm.mbarrier_try_wait(self, barrier, parity, state_type=int32)
            return (arith.xori(self, ready, 1, int1),)

        self.while_(pending, lambda: ())

    def func(self, name, max_threads=None, min_blocks=None, ftz=False, cluster=None, max_registers=None):
        """The gpu.func text of this body as kernel `name`. max_threads: nvvm.maxntid (an int or a tuple), min_blocks:
        nvvm.minctasm (the blocks per SM to plan registers for). ftz: f32 denormals flush to zero in the whole function, so the
        f32 / f32x2 arith ops get .ftz (nvvm ops with an ftz flag still take their own). cluster: the CTAs per cluster (x, y, z;
        .reqnctapercluster), max_registers: nvvm.maxnreg."""
        attrs = nvvm.kernel_attrs(max_threads=max_threads, min_blocks=min_blocks, cluster=cluster,
                                  max_registers=max_registers)
        if ftz:
            attrs[llvm.DENORMAL_FPENV] = llvm.FTZ_F32
        return super().func(name, attrs=attrs)


def module(funcs, name="kernels"):
    """The gpu.module text holding the gpu.func texts `funcs` (compiled by the NVGPU runtime)."""
    top = OpBuilder()
    gpu.module(top, name, lambda region: region.lines.extend(line for text in funcs for line in text.splitlines()))
    return "\n".join(top.lines) + "\n"


def kernel_module_text(specs):
    builder = OpBuilder()

    def emit_kernels(region):
        for spec in specs:
            region.lines.extend(spec.text.splitlines())

    def emit_module(region):
        gpu.module(region, "kernels", emit_kernels)

    builtin.module(builder, emit_module, attrs={gpu.CONTAINER_MODULE: None})
    return "\n".join(builder.lines) + "\n", specs
