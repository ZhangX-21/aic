"""Standalone RMSNorm using the KV preparation reduction."""
from aic.core.codegen.dtypes import GLOBAL_PTR, f32_hex, int32, vector as vector_type
from aic.core.codegen.nvgpu.common.kernel import KernelBuilder
from aic.core.codegen.nvgpu.common.memory import byte_offset
from aic.core.codegen.nvgpu.sm100.mla.fusion import rmsnorm512_words
from aic.core.codegen.packing import bf16_halves, words
from aic.core.dialects import arith, nvvm, vector


def emit_rms512(plan):
    b = KernelBuilder([GLOBAL_PTR] * 3)
    x, weight, out = b.args
    thread = b.read_thread_x()
    lane = arith.andi(b, thread, 31, int32)
    row = b.read_block_x()
    if plan.threads > 32:
        base = arith.muli(b, row, plan.threads // 32, int32)
        row = arith.addi(b, base, arith.shrui(b, thread, 5, int32), int32)
    ty = vector_type(8, int32)

    def address(pointer, stride):
        if stride and plan.problem.rows > 1:
            pointer = b.gep(pointer, byte_offset(b, row, stride * 2))
        return b.gep(pointer, byte_offset(b, lane, 32))

    def load(pointer):
        n = plan.load_words
        chunks = [b.ld(pointer, vector_type(n, int32), off, alignment=4*n) for off in range(0, 32, 4*n)]
        return [v for chunk in chunks for w in words(b, chunk, n) for v in bf16_halves(b, w)]

    gamma = load(address(weight, 0))
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.WAIT)
    values = load(address(x, plan.problem.stride))
    result = rmsnorm512_words(b, values, gamma, f32_hex(plan.problem.eps))
    b.st(vector.from_elements(b, result, ty), address(out, 512), ty, alignment=32)
    nvvm.griddepcontrol(b, nvvm.GridDepActionKind.LAUNCH_DEPENDENTS)
    return b.func("mla_rmsnorm512", max_threads=plan.threads)
