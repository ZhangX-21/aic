"""NVIDIA conversions and flush-to-zero operations emitted through NVVM intrinsics."""

from aic.core.codegen.dtypes import bfloat16x2, float32, float32x2, int32
from aic.core.dialects import arith, llvm, nvvm


def bf16x2(b, hi, lo):
    """cvt.rn.bf16x2.f32: the f32 pair as one word, lo in the low half"""
    hi_pair = nvvm.convert_f32x2_to_bf16x2(b, hi, lo, rnd=nvvm.FPRoundingMode.RN)
    return llvm.bitcast(b, hi_pair, bfloat16x2, int32)


def ftz_max(b, x, y):
    """max.ftz.f32"""
    return llvm.call_intrinsic(b, "llvm.nvvm.fmax.ftz.f", [x, y], [float32, float32], [float32])


def ftz_min(b, x, y):
    return llvm.call_intrinsic(b, "llvm.nvvm.fmin.ftz.f", [x, y], [float32, float32], [float32])


def fma_f32x2(b, x, y, z):
    """Keep the packed FMA intrinsic. Vector math.fma can lower to scalar fmaf calls."""
    return llvm.call_intrinsic(b, "llvm.fma.v2f32", [x, y, z], [float32x2] * 3, [float32x2])


def ceil_ftz(b, x):
    return llvm.call_intrinsic(b, "llvm.nvvm.ceil.ftz.f", [x], [float32], [float32])


def rcp_rn(b, x):
    return llvm.call_intrinsic(b, "llvm.nvvm.rcp.rn.f", [x], [float32], [float32])


def rcp_rn_ftz(b, x):
    return llvm.call_intrinsic(b, "llvm.nvvm.rcp.rn.ftz.f", [x], [float32], [float32])


def saturate_ftz(b, x):
    return llvm.call_intrinsic(b, "llvm.nvvm.saturate.ftz.f", [x], [float32], [float32])


def fmin_xorsign_abs(b, x, y):
    return llvm.call_intrinsic(b, "llvm.nvvm.fmin.xorsign.abs.f", [x, y], [float32, float32], [float32])


def bf16x2_max_abs(b, x, y):
    return llvm.call_intrinsic(b, "llvm.nvvm.fmax.xorsign.abs.bf16x2", [x, y], [bfloat16x2] * 2, [bfloat16x2])


def div_approx_ftz(b, x, y):
    return llvm.call_intrinsic(b, "llvm.nvvm.div.approx.ftz.f", [x, y], [float32, float32], [float32])


def f2ui_rz_ftz(b, x):
    return llvm.call_intrinsic(b, "llvm.nvvm.f2ui.rz.ftz", [x], [float32], [int32])


def sigmoid_rn(b, x):
    """sigmoid_rn(x) = rcp.rn.ftz(1 + __nv_expf(-x)) with __nv_expf's fast-math sequence."""
    t = nvvm.fma(b, x, b.f32("0xBBBB989D"), b.f32(0.5), nvvm.FPRoundingMode.RN, float32, ftz=True)
    t = saturate_ftz(b, t)
    j = nvvm.fma(b, t, b.f32("0x437C0000"), b.f32("0x4B400001"), nvvm.FPRoundingMode.RM, float32, ftz=True)
    j_sum = nvvm.addf(b, j, b.f32("0xCB40007F"), float32, ftz=True)
    u = arith.negf(b, j_sum, float32)
    u_const = b.f32("0xB2A57060")
    x_acc = nvvm.fma(b, x, b.f32("0xBFB8AA3B"), u, nvvm.FPRoundingMode.RN, float32, ftz=True)
    u = nvvm.fma(b, x, u_const, x_acc, nvvm.FPRoundingMode.RN, float32, ftz=True)
    j_i32 = arith.bitcast(b, j, float32, int32)
    j_shifted = arith.shli(b, j_i32, 23, int32)
    scale = arith.bitcast(b, j_shifted, int32, float32)
    u_exp = nvvm.ex2(b, u, float32, ftz=True)
    e = nvvm.mulf(b, u_exp, scale, float32, ftz=True)
    denominator = nvvm.addf(b, b.f32(1.0), e, float32, rnd=nvvm.FPRoundingMode.RN, ftz=True)
    return rcp_rn_ftz(b, denominator)
