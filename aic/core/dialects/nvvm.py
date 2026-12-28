"""Builders for the NVVM dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/LLVMIR/NVVMOps.td), one per op,
printed in the op's assemblyFormat (the custom printers of NVVMDialect.cpp for mma.sync, mma.sp.sync, mma.block_scale and
mma.sp.block_scale); the dotted mnemonics are named with underscores (nvvm.mbarrier.arrive.expect_tx is
mbarrier_arrive_expect_tx, nvvm.read.ptx.sreg.tid.x is read_ptx_sreg_tid_x).

Operands are SSA names. The types the format prints are parameters; the ones ODS fixes (i32 counts, the !llvm.ptr<N> of a
fixed address space) are filled in. Enums are given by keyword ("rn", "row", "cta", "shape_32x32b") and printed in the form
the format uses: `rnd = <rn>`, `layout = <row>`, `scope = cta`. Optional operands, unit attributes and defaulted attributes
are keyword-only and left out of the text when unset, as MLIR prints them. Matrix shapes are (m, n) / (m, n, k) tuples.

The special-register reads (nvvm.read.ptx.sreg.*) are generated from the _SREGS table at the end: read(ty, range=(lo, hi)).
"""

import sys

from ..dtypes import (
    float4_e2m1fn, float6_e2m3fn, float8_e4m3fn, float8_e8m0fnu, float32, int1, int8, int16, int32, int64,
)
from ..ir.asm import matrix_shape, scalable_axes, string
from ..ir.builder import BoundDialect, Value, check_operands, typed_results, unpack_operands
from .nvvm_attrs import (
    CTAGroup,
    FPRoundingMode,
    GridDepActionKind,
    LdStMatrixEltType,
    LoadCacheModifierKind,
    MMALayout,
    MMATypes,
    MemScopeKind,
    PermuteMode,
    PrefetchCacheLevel,
    ProxyKind,
    ReductionKind,
    SaturationMode,
    SharedSpace,
    ShflKind,
    Tcgen05CpMulticast,
    Tcgen05CpShape,
    Tcgen05CpSrcFormat,
    Tcgen05FenceKind,
    Tcgen05LdStShape,
    Tcgen05MMABlockScale,
    Tcgen05MMAKind,
    Tcgen05WaitKind,
)

PTR = "!llvm.ptr"
GLOBAL = "!llvm.ptr<1>"
SHARED = "!llvm.ptr<3>"
TMEM = "!llvm.ptr<6>"
SHARED_CLUSTER = "!llvm.ptr<7>"


MAXNREG = "nvvm.maxnreg"


def kernel_attrs(*, max_threads=None, min_blocks=None, cluster=None, max_registers=None):
    """NVVM launch bounds, cluster dimensions and register limit on a GPU function."""
    def positive_i32(value):
        if type(value) is not int or not 0 < value < 2**31:
            raise ValueError(f"expected a positive i32 launch attribute, got {value!r}")
        return value

    def dims_attr(dims):
        return f"array<{int32}: {', '.join((str(positive_i32(d)) for d in dims))}>"

    attrs = {}
    if max_threads is not None:
        dims = max_threads if isinstance(max_threads, (tuple, list)) else (max_threads,)
        if not 1 <= len(dims) <= 3:
            raise ValueError("nvvm.maxntid requires one to three dimensions")
        attrs["nvvm.maxntid"] = dims_attr(dims)
    if min_blocks is not None:
        attrs["nvvm.minctasm"] = f"{positive_i32(min_blocks)} : {int32}"
    if cluster is not None:
        if len(cluster) != 3:
            raise ValueError("nvvm.cluster_dim requires three dimensions")
        attrs["nvvm.cluster_dim"] = dims_attr(cluster)
    if max_registers is not None:
        attrs[MAXNREG] = f"{positive_i32(max_registers)} : {int32}"
    return attrs


def on(builder):
    """This dialect bound to `builder`: nvvm.on(builder).read_ptx_sreg_tid_x() is nvvm.read_ptx_sreg_tid_x(builder)."""
    return BoundDialect(sys.modules[__name__], builder)


def _opt(entries):
    """` key = value` for every (key, value) whose value is not None, in the order of the op's format."""
    return "".join(f" {k} = {v}" for k, v in entries if v is not None)


def _angle(value):
    return None if value is None else f"<{value}>"


def _true(flag):
    return "true" if flag else None


def _shape(shape, axes="mnk"):
    shape = matrix_shape(shape, len(axes))
    return "<" + ", ".join(f"{d} = {v}" for d, v in zip(axes, shape, strict=True)) + ">"


def _ssa(values):
    return ", ".join(values)


def _types(types):
    return ", ".join(types)


# --- float arithmetic ------------------------------------------------------------------------------------------------

def _binary_float(builder, mnemonic, lhs, rhs, ty, props):
    return Value(builder.create(f"nvvm.{mnemonic} {lhs}, {rhs}{_opt(props)} : {ty}"), ty)


def addf(builder, lhs, rhs, ty=float32, *, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None, ftz=False):
    """nvvm.addf (add.rnd.ftz.sat); rnd: rn / rz / rm / rp, sat: sat."""
    return _binary_float(builder, "addf", lhs, rhs, ty, [("rnd", _angle(rnd)), ("sat", _angle(sat)), ("ftz", _true(ftz))])


def subf(builder, lhs, rhs, ty=float32, *, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None, ftz=False):
    return _binary_float(builder, "subf", lhs, rhs, ty, [("rnd", _angle(rnd)), ("sat", _angle(sat)), ("ftz", _true(ftz))])


def mulf(builder, lhs, rhs, ty=float32, *, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None, ftz=False):
    return _binary_float(builder, "mulf", lhs, rhs, ty, [("rnd", _angle(rnd)), ("sat", _angle(sat)), ("ftz", _true(ftz))])


def divf(builder, lhs, rhs, ty=float32, *, rnd: FPRoundingMode | None = None, ftz=False, approx=False, full=False):
    """nvvm.divf: div.rnd / div.approx / div.full (f32), div.rnd (f64)."""
    return _binary_float(builder, "divf", lhs, rhs, ty, [("rnd", _angle(rnd)), ("ftz", _true(ftz)), ("approx", _true(approx)),
                                                         ("full", _true(full))])


def fma(builder, a, b, c, rnd: FPRoundingMode, ty=float32, *, sat: SaturationMode | None = None, ftz=False, relu=False, oob=False):
    """nvvm.fma: a * b + c with the rounding mode `rnd` (required)."""
    props = _opt([("sat", _angle(sat)), ("ftz", _true(ftz)), ("relu", _true(relu)), ("oob", _true(oob))])
    return Value(builder.create(f"nvvm.fma {a}, {b}, {c}, rnd = <{rnd}>{props} : {ty}"), ty)


def sqrt(builder, src, rnd: FPRoundingMode, ty=float32, *, ftz=False):
    """nvvm.sqrt: sqrt.rnd (rnd required)."""
    return Value(builder.create(f"nvvm.sqrt {src}, rnd = <{rnd}>{_opt([('ftz', _true(ftz))])} : {ty}"), ty)


def _unary_float(builder, mnemonic, src, ty, ftz):
    return Value(builder.create(f"nvvm.{mnemonic} {src}{_opt([('ftz', _true(ftz))])} : {ty}"), ty)


def sqrt_approx(builder, src, ty=float32, *, ftz=False):
    return _unary_float(builder, "sqrt.approx", src, ty, ftz)


def rsqrt(builder, src, ty=float32, *, ftz=False):
    """nvvm.rsqrt: rsqrt.approx (f32 / f64)."""
    return _unary_float(builder, "rsqrt", src, ty, ftz)


def sin(builder, src, ty=float32, *, ftz=False):
    return _unary_float(builder, "sin", src, ty, ftz)


def cos(builder, src, ty=float32, *, ftz=False):
    return _unary_float(builder, "cos", src, ty, ftz)


def log2(builder, src, ty=float32, *, ftz=False):
    return _unary_float(builder, "log2", src, ty, ftz)


def ex2(builder, src, ty=float32, *, ftz=False):
    """nvvm.ex2: ex2.approx on f32, vector<1xf32> or packed pairs of f16 or bf16."""
    return _unary_float(builder, "ex2", src, ty, ftz)


def rcp_approx_ftz_f(builder, arg):
    """nvvm.rcp.approx.ftz.f: 1 / arg on f32."""
    name = builder.create(f"nvvm.rcp.approx.ftz.f {arg} : f32")
    return Value(name, float32)


# --- conversions -----------------------------------------------------------------------------------------------------

def convert_float_to_tf32(builder, src, *, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None, relu=False):
    """nvvm.convert.float.to.tf32: the f32 `src` as tf32 in an i32; rnd: rn / rna / rz / rs, sat: satfinite."""
    name = builder.create(f"nvvm.convert.float.to.tf32 {src}"
                          + _opt([("rnd", _angle(rnd)), ("sat", _angle(sat)), ("relu", _true(relu))]))
    return Value(name, int32)


def _f32x2_to_16x2(builder, mnemonic, src_hi, src_lo, ty, random_bits, rnd, sat, relu, pzo):
    props = _opt([("random_bits", random_bits), ("rnd", _angle(rnd)), ("sat", _angle(sat)), ("relu", _true(relu)),
                  ("pzo", _true(pzo))])
    name = builder.create(f"nvvm.convert.{mnemonic} {src_hi}, {src_lo}{props} : {ty}")
    return Value(name, ty)


def convert_f32x2_to_f16x2(builder, src_hi, src_lo, *, random_bits=None, rnd: FPRoundingMode | None = None,
                           sat: SaturationMode | None = None, relu=False, pzo=False):
    """nvvm.convert.f32x2.to.f16x2 into a vector<2xf16>; random_bits: the i32 of stochastic rounding (rnd rs)."""
    return _f32x2_to_16x2(builder, "f32x2.to.f16x2", src_hi, src_lo, "vector<2xf16>", random_bits, rnd, sat, relu, pzo)


def convert_f32x2_to_bf16x2(builder, src_hi, src_lo, *, random_bits=None, rnd: FPRoundingMode | None = None,
                            sat: SaturationMode | None = None, relu=False, pzo=False):
    return _f32x2_to_16x2(builder, "f32x2.to.bf16x2", src_hi, src_lo, "vector<2xbf16>", random_bits, rnd, sat, relu, pzo)


def _pack(builder, mnemonic, operands, scale_factor, props, src_type, result_type, dst_ty):
    types = f"{result_type}({dst_ty})"
    if src_type != float32:
        types = f"{src_type} -> {types}"
    scale = f", {scale_factor}" if scale_factor else ""
    name = builder.create(f"nvvm.convert.{mnemonic} {_ssa(operands)}{scale}{_opt(props)} : {types}")
    return Value(name, result_type)


def _narrow_props(rnd, sat, relu, pzo, with_sat):
    props = [("rnd", _angle(rnd))] + ([("sat", _angle(sat))] if with_sat else [])
    return props + [("relu", _true(relu)), ("pzo", _true(pzo))]


def convert_bf16x2_to_f4x2(builder, src, dst_ty=float4_e2m1fn, *,
                           scale_factor=None, rnd: FPRoundingMode | None = None, relu=False, pzo=False):
    """nvvm.convert.bf16x2.to.f4x2: the vector<2xbf16> `src` as two dst_ty values packed in an i8."""
    return _pack(builder, "bf16x2.to.f4x2", [src], scale_factor, _narrow_props(rnd, None, relu, pzo, False),
                 "vector<2xbf16>", int8, dst_ty)


def convert_bf16x2_to_f6x2(builder, src, dst_ty=float6_e2m3fn, result_type=int16, *,
                           scale_factor=None, rnd: FPRoundingMode | None = None, relu=False,
                           pzo=False):
    return _pack(builder, "bf16x2.to.f6x2", [src], scale_factor, _narrow_props(rnd, None, relu, pzo, False),
                 "vector<2xbf16>", result_type, dst_ty)


def convert_bf16x2_to_f8x2(builder, src, dst_ty=float8_e4m3fn, result_type=int16, *,
                           scale_factor=None, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None,
                           relu=False, pzo=False):
    return _pack(builder, "bf16x2.to.f8x2", [src], scale_factor, _narrow_props(rnd, sat, relu, pzo, True),
                 "vector<2xbf16>", result_type, dst_ty)


def convert_f16x2_to_f4x2(builder, src, dst_ty=float4_e2m1fn, *,
                          scale_factor=None, rnd: FPRoundingMode | None = None, relu=False, pzo=False):
    return _pack(builder, "f16x2.to.f4x2", [src], scale_factor, _narrow_props(rnd, None, relu, pzo, False),
                 "vector<2xf16>", int8, dst_ty)


def convert_f16x2_to_f6x2(builder, src, dst_ty=float6_e2m3fn, result_type=int16, *,
                          scale_factor=None, rnd: FPRoundingMode | None = None, relu=False,
                          pzo=False):
    return _pack(builder, "f16x2.to.f6x2", [src], scale_factor, _narrow_props(rnd, None, relu, pzo, False),
                 "vector<2xf16>", result_type, dst_ty)


def convert_f16x2_to_f8x2(builder, src, dst_ty=float8_e4m3fn, result_type=int16, *,
                          scale_factor=None, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None,
                          relu=False, pzo=False):
    return _pack(builder, "f16x2.to.f8x2", [src], scale_factor, _narrow_props(rnd, sat, relu, pzo, True),
                 "vector<2xf16>", result_type, dst_ty)


def convert_f32x2_to_f4x2(builder, a, b, dst_ty=float4_e2m1fn, *,
                          scale_factor=None, rnd: FPRoundingMode | None = None, relu=False, pzo=False):
    """nvvm.convert.f32x2.to.f4x2: the f32 pair (a, b) as two dst_ty values packed in an i8."""
    return _pack(builder, "f32x2.to.f4x2", [a, b], scale_factor, _narrow_props(rnd, None, relu, pzo, False), float32, int8, dst_ty)


def convert_f32x2_to_f6x2(builder, a, b, dst_ty=float6_e2m3fn, result_type=int16, *,
                          scale_factor=None, rnd: FPRoundingMode | None = None, relu=False,
                          pzo=False):
    return _pack(builder, "f32x2.to.f6x2", [a, b], scale_factor, _narrow_props(rnd, None, relu, pzo, False),
                 float32, result_type, dst_ty)


def convert_f32x2_to_f8x2(builder, a, b, dst_ty=float8_e4m3fn, result_type=int16, *,
                          scale_factor=None, rnd: FPRoundingMode | None = None, sat: SaturationMode | None = None,
                          relu=False, pzo=False):
    return _pack(builder, "f32x2.to.f8x2", [a, b], scale_factor, _narrow_props(rnd, sat, relu, pzo, True),
                 float32, result_type, dst_ty)


def convert_bf16x2_to_s2f6x2(builder, src, result_type=int16, *, scale_factor=None, relu=False):
    """nvvm.convert.bf16x2.to.s2f6x2: the vector<2xbf16> `src` as two scaled s2f6 values."""
    props = _opt([("scale_factor", scale_factor), ("relu", _true(relu))])
    name = builder.create(f"nvvm.convert.bf16x2.to.s2f6x2 {src}{props} : vector<2xbf16> -> {result_type}")
    return Value(name, result_type)


def convert_f32x2_to_s2f6x2(builder, a, b, result_type=int16, *, scale_factor=None, relu=False):
    props = _opt([("scale_factor", scale_factor), ("relu", _true(relu))])
    name = builder.create(f"nvvm.convert.f32x2.to.s2f6x2 {a}, {b}{props} : {result_type}")
    return Value(name, result_type)


def _f32x4(builder, mnemonic, src, rbits, dst_ty, result_type, relu):
    name = builder.create(f"nvvm.convert.f32x4.to.{mnemonic} {src}, {rbits}{_opt([('relu', _true(relu))])} : vector<4xf32> -> "
                          f"{result_type}({dst_ty})")
    return Value(name, result_type)


def convert_f32x4_to_f4x4(builder, src, rbits, dst_ty=float4_e2m1fn, *, relu=False):
    """nvvm.convert.f32x4.to.f4x4: the vector<4xf32> `src`, stochastically rounded with the i32 `rbits`, packed in an i16."""
    return _f32x4(builder, "f4x4", src, rbits, dst_ty, int16, relu)


def convert_f32x4_to_f6x4(builder, src, rbits, dst_ty=float6_e2m3fn, *, relu=False):
    return _f32x4(builder, "f6x4", src, rbits, dst_ty, "vector<4xi8>", relu)


def convert_f32x4_to_f8x4(builder, src, rbits, dst_ty=float8_e4m3fn, *, relu=False):
    return _f32x4(builder, "f8x4", src, rbits, dst_ty, "vector<4xi8>", relu)


def _unpack(builder, mnemonic, src, src_type, src_ty, dst_type, props):
    name = builder.create(f"nvvm.convert.{mnemonic} {src}{_opt(props)} : {src_type}({src_ty}) -> {dst_type}")
    return Value(name, dst_type)


def convert_f4x2_to_bf16x2(builder, src, src_ty=float4_e2m1fn, *, scale_factor=None, sat: SaturationMode | None = None, relu=False):
    """nvvm.convert.f4x2.to.bf16x2: the two src_ty values packed in the i8 `src` as a vector<2xbf16>."""
    return _unpack(builder, "f4x2.to.bf16x2", src, int8, src_ty, "vector<2xbf16>",
                   [("scale_factor", scale_factor), ("sat", _angle(sat)), ("relu", _true(relu))])


def convert_f4x2_to_f16x2(builder, src, src_ty=float4_e2m1fn, *, relu=False):
    return _unpack(builder, "f4x2.to.f16x2", src, int8, src_ty, "vector<2xf16>", [("relu", _true(relu))])


def convert_f6x2_to_bf16x2(builder, src, src_ty=float6_e2m3fn, *, scale_factor=None, sat: SaturationMode | None = None, relu=False):
    return _unpack(builder, "f6x2.to.bf16x2", src, "vector<2xi8>", src_ty, "vector<2xbf16>",
                   [("scale_factor", scale_factor), ("sat", _angle(sat)), ("relu", _true(relu))])


def convert_f6x2_to_f16x2(builder, src, src_ty=float6_e2m3fn, *, relu=False):
    return _unpack(builder, "f6x2.to.f16x2", src, "vector<2xi8>", src_ty, "vector<2xf16>", [("relu", _true(relu))])


def convert_f8x2_to_bf16x2(builder, src, src_ty=float8_e8m0fnu, *, scale_factor=None, sat: SaturationMode | None = None, relu=False):
    return _unpack(builder, "f8x2.to.bf16x2", src, "vector<2xi8>", src_ty, "vector<2xbf16>",
                   [("scale_factor", scale_factor), ("sat", _angle(sat)), ("relu", _true(relu))])


def convert_f8x2_to_f16x2(builder, src, src_ty=float8_e4m3fn, *, relu=False):
    return _unpack(builder, "f8x2.to.f16x2", src, "vector<2xi8>", src_ty, "vector<2xf16>", [("relu", _true(relu))])


def convert_s2f6x2_to_bf16x2(builder, src, *, scale_factor=None, sat: SaturationMode | None = None, relu=False):
    props = _opt([("scale_factor", scale_factor), ("sat", _angle(sat)), ("relu", _true(relu))])
    name = builder.create(f"nvvm.convert.s2f6x2.to.bf16x2 {src}{props} : vector<2xi8> -> vector<2xbf16>")
    return Value(name, "vector<2xbf16>")


# --- barriers, fences and warp-level sync ----------------------------------------------------------------------------

def _aligned(aligned):
    return None if aligned else "false"


def barrier(builder, *, barrier_id=None, number_of_threads=None, aligned=True):
    """nvvm.barrier (bar.sync / barrier.sync); barrier_id, number_of_threads: i32 SSA values."""
    props = _opt([("id", barrier_id), ("number_of_threads", number_of_threads), ("aligned", _aligned(aligned))])
    return builder.create(f"nvvm.barrier{props}", results=0)


def barrier_arrive(builder, number_of_threads, *, barrier_id=None, aligned=True):
    return builder.create(f"nvvm.barrier.arrive{_opt([('id', barrier_id)])} number_of_threads = {number_of_threads}"
                          + _opt([("aligned", _aligned(aligned))]), results=0)


def barrier_reduction(builder, kind, predicate, *, barrier_id=None, aligned=True):
    """nvvm.barrier.reduction (bar.red.{and,or,popc}) of the i32 `predicate`; returns the i32 result."""
    name = builder.create(f"nvvm.barrier.reduction #nvvm.reduction<{kind}> {predicate}{_opt([('id', barrier_id)])} -> i32"
                          + _opt([("aligned", _aligned(aligned))]))
    return Value(name, int32)


def bar_warp_sync(builder, mask):
    return builder.create(f"nvvm.bar.warp.sync {mask} : i32", results=0)


def _maybe_aligned(builder, mnemonic, aligned):
    return builder.create(f"nvvm.{mnemonic}" + (" aligned" if aligned else ""), results=0)


def cluster_arrive(builder, aligned=False):
    return _maybe_aligned(builder, "cluster.arrive", aligned)


def cluster_arrive_relaxed(builder, aligned=False):
    return _maybe_aligned(builder, "cluster.arrive.relaxed", aligned)


def cluster_wait(builder, aligned=False):
    return _maybe_aligned(builder, "cluster.wait", aligned)


def _plain(builder, mnemonic):
    return builder.create(f"nvvm.{mnemonic}", results=0)


def breakpoint(builder):  # noqa: A001
    return _plain(builder, "breakpoint")


def exit(builder):  # noqa: A001
    return _plain(builder, "exit")


def fence_mbarrier_init(builder):
    return _plain(builder, "fence.mbarrier.init")


def fence_sc_cluster(builder):
    return _plain(builder, "fence.sc.cluster")


def cp_async_commit_group(builder):
    return _plain(builder, "cp.async.commit.group")


def cp_async_bulk_commit_group(builder):
    return _plain(builder, "cp.async.bulk.commit.group")


def wgmma_fence_aligned(builder):
    return _plain(builder, "wgmma.fence.aligned")


def wgmma_commit_group_sync_aligned(builder):
    return _plain(builder, "wgmma.commit.group.sync.aligned")


def memory_barrier(builder, scope: MemScopeKind):
    """nvvm.memory.barrier (membar / fence.sc) at scope cta / cluster / gpu / sys."""
    return builder.create(f"nvvm.memory.barrier {scope}", results=0)


def fence_proxy(builder, kind: ProxyKind, *, space: SharedSpace | None = None):
    """nvvm.fence.proxy: kind alias / async / async.global / async.shared / tensormap / generic; space: cta / cluster."""
    return builder.create(f"nvvm.fence.proxy <{ProxyKind(kind)}>" + (f", space = <{SharedSpace(space)}>" if space is not None else ""), results=0)


def _proxies(from_proxy, to_proxy):
    return _opt([("from_proxy", _angle(from_proxy)), ("to_proxy", _angle(to_proxy))])


def fence_proxy_acquire(builder, scope: MemScopeKind, addr, size, *, from_proxy: ProxyKind | None = None,
                        to_proxy: ProxyKind | None = None):
    """nvvm.fence.proxy.acquire of the generic !llvm.ptr `addr` (`size` bytes, i32) at `scope`."""
    return builder.create(f"nvvm.fence.proxy.acquire {scope} {addr}, {size}{_proxies(from_proxy, to_proxy)}", results=0)


def fence_proxy_release(builder, scope: MemScopeKind, *, from_proxy: ProxyKind | None = None, to_proxy: ProxyKind | None = None):
    return builder.create(f"nvvm.fence.proxy.release {scope}{_proxies(from_proxy, to_proxy)}", results=0)


def fence_proxy_sync_restrict(builder, order, *, from_proxy: ProxyKind | None = None, to_proxy: ProxyKind | None = None):
    """nvvm.fence.proxy.sync_restrict: order acquire / release."""
    return builder.create(f"nvvm.fence.proxy.sync_restrict <{order}>{_proxies(from_proxy, to_proxy)}", results=0)


def fence_sync_restrict(builder, order):
    return builder.create(f"nvvm.fence.sync_restrict <{order}>", results=0)


def griddepcontrol(builder, kind: GridDepActionKind):
    """nvvm.griddepcontrol: kind wait / launch_dependents."""
    return builder.create(f"nvvm.griddepcontrol {kind}", results=0)


def setmaxregister(builder, action, reg_count):
    """nvvm.setmaxregister: action increase / decrease, reg_count an integer (24 .. 256, a multiple of 8)."""
    return builder.create(f"nvvm.setmaxregister {action} {reg_count}", results=0)


def nanosleep(builder, duration):
    return builder.create(f"nvvm.nanosleep {duration}", results=0)


def pmevent(builder, *, event_id=None, mask=None):
    """nvvm.pmevent: event_id (0 .. 15) or mask (a 16-bit integer)."""
    if (event_id is None) == (mask is None):
        raise ValueError("nvvm.pmevent requires exactly one of event_id or mask")
    return builder.create("nvvm.pmevent" + _opt([("id", event_id), ("mask", mask)]), results=0)


def elect_sync(builder, *, membermask=None):
    """nvvm.elect.sync: i1, true in one lane of `membermask` (an i32 SSA value, all lanes by default)."""
    name = builder.create("nvvm.elect.sync" + (f" {membermask}" if membermask else "") + " -> i1")
    return Value(name, int1)


def vote_sync(builder, kind, mask, predicate, result_type=None):
    """nvvm.vote.sync: kind any / all / uni (i1) or ballot (i32)."""
    result_type = result_type or (int32 if kind == "ballot" else int1)
    name = builder.create(f"nvvm.vote.sync {kind} {mask}, {predicate} -> {result_type}")
    return Value(name, result_type)


def match_sync(builder, kind, thread_mask, val, val_type=int32, result_type=None):
    """nvvm.match.sync: kind any (i32) or all (!llvm.struct<(i32, i1)>) of the i32 / i64 `val`."""
    result_type = result_type or (int32 if kind == "any" else "!llvm.struct<(i32, i1)>")
    name = builder.create(f"nvvm.match.sync {kind} {thread_mask}, {val} : {val_type} -> {result_type}")
    return Value(name, result_type)


def shfl_sync(builder, kind: ShflKind, thread_mask, val, offset, mask_and_clamp, val_type=int32, result_type=None, *,
              return_value_and_is_valid=False):
    """nvvm.shfl.sync: kind bfly / up / down / idx; with return_value_and_is_valid the result is !llvm.struct<(T, i1)>."""
    if result_type is None:
        result_type = f"!llvm.struct<({val_type}, i1)>" if return_value_and_is_valid else val_type
    flag = " return_value_and_is_valid" if return_value_and_is_valid else ""
    name = builder.create(f"nvvm.shfl.sync {kind} {thread_mask}, {val}, {offset}, {mask_and_clamp}{flag} : {val_type} -> "
                          f"{result_type}")
    return Value(name, result_type)


def redux_sync(builder, kind: ReductionKind, val, mask_and_clamp, ty=int32, *, abs=False, nan=False):  # noqa: A002
    """nvvm.redux.sync: kind add / and / max / min / or / umax / umin / xor on i32, fmin / fmax on f32 (abs, nan)."""
    name = builder.create(f"nvvm.redux.sync {kind} {val}, {mask_and_clamp}{_opt([('abs', _true(abs)), ('nan', _true(nan))])} : "
                          f"{ty} -> {ty}")
    return Value(name, ty)


def prmt(builder, mode: PermuteMode, selector, lo, *, hi=None):
    """nvvm.prmt (byte permute): mode default / f4e / b4e / rc8 / ecl / ecr / rc16."""
    name = builder.create(f"nvvm.prmt <{mode}> {selector}, {lo}" + (f", {hi}" if hi else "") + " : i32")
    return Value(name, int32)


def mapa(builder, a, b, a_type=SHARED, result_type=SHARED_CLUSTER):
    """nvvm.mapa: the address `a` in the shared memory of CTA `b` (i32) of the cluster."""
    name = builder.create(f"nvvm.mapa {a}, {b} : {a_type} -> {result_type}")
    return Value(name, result_type)


def dot_accumulate_2way(builder, a, a_type, b, b_type, c, b_hi):
    """nvvm.dot.accumulate.2way (dp2a): a vector<2xi16>, b vector<4xi8>, a_type / b_type signed or unsigned; b_hi: use the
    upper half of b."""
    name = builder.create(f"nvvm.dot.accumulate.2way {a} <{a_type}>, {b} <{b_type}>, {c}, b_hi = {str(bool(b_hi)).lower()} : "
                          "vector<2xi16>, vector<4xi8>")
    return Value(name, int32)


def dot_accumulate_4way(builder, a, a_type, b, b_type, c):
    """nvvm.dot.accumulate.4way (dp4a) of two vector<4xi8>."""
    name = builder.create(f"nvvm.dot.accumulate.4way {a} <{a_type}>, {b} <{b_type}>, {c} : vector<4xi8>, vector<4xi8>")
    return Value(name, int32)


def inline_ptx(builder, ptx, *, read_only=(), read_write=(), memory_clobber=False, predicate=None, result_types=()):
    """nvvm.inline_ptx of the PTX `ptx` ({$r0}, {$rw0}, {$w0} name the operands); read_only / read_write: (ssa, type) pairs,
    result_types: the write-only results."""
    result_types = tuple(result_types)
    text = f"nvvm.inline_ptx {string(ptx)}"
    for keyword, pairs in (("ro", read_only), ("rw", read_write)):
        if pairs:
            values, types = unpack_operands("nvvm.inline_ptx", pairs)
            text += f" {keyword}({_ssa(values)} : {_types(types)})"
    if memory_clobber:
        text += " memory_clobber = true"
    if predicate:
        text += f", predicate = {predicate}"
    if result_types:
        text += f" -> {_types(result_types)}"
    name = builder.create(text, results=len(result_types))
    return typed_results(name, result_types)


# --- mbarriers ---------------------------------------------------------------------------------------------------------

def _scope(scope, relaxed=False):
    return _opt([("scope", scope), ("relaxed", _true(relaxed))])


def _arrow(result_type):
    return f" -> {result_type}" if result_type else ""


def mbarrier_init(builder, addr, count, addr_type=SHARED, *, layout=None, predicate=None):
    """nvvm.mbarrier.init of the mbarrier at `addr` for `count` (i32) arrivals."""
    types = [addr_type, int32] + ([int1] if predicate else [])
    return builder.create(f"nvvm.mbarrier.init {addr}, {count}{_opt([('layout', layout)])}"
                          + (f", predicate = {predicate}" if predicate else "") + f" : {_types(types)}", results=0)


def mbarrier_inval(builder, addr, addr_type=SHARED):
    return builder.create(f"nvvm.mbarrier.inval {addr} : {addr_type}", results=0)


def mbarrier_check_layout(builder, addr, addr_type=SHARED, *, layout=None):
    name = builder.create(f"nvvm.mbarrier.check_layout {addr}{_opt([('layout', layout)])} : {addr_type} -> i1")
    return Value(name, int1)


def _arrive(builder, mnemonic, addr, addr_type, count, multicast_mask, scope, relaxed, result_type):
    text = (f"nvvm.mbarrier.{mnemonic} {addr}" + (f", {count}" if count else "") + _opt([("multicast_mask", multicast_mask)])
            + _scope(scope, relaxed) + f" : {addr_type}" + _arrow(result_type))
    types = (result_type,) if result_type else ()
    return typed_results(builder.create(text, results=len(types)), types)


def mbarrier_arrive(builder, addr, addr_type=SHARED, *, count=None, multicast_mask=None,
                    scope: MemScopeKind | None = None, relaxed=False,
                    result_type=int64):
    """nvvm.mbarrier.arrive on the mbarrier at `addr`; returns the i64 state (result_type None: no result, as for a
    shared::cluster address)."""
    return _arrive(builder, "arrive", addr, addr_type, count, multicast_mask, scope, relaxed, result_type)


def mbarrier_arrive_drop(builder, addr, addr_type=SHARED, *, count=None, multicast_mask=None,
                         scope: MemScopeKind | None = None, relaxed=False,
                         result_type=int64):
    return _arrive(builder, "arrive_drop", addr, addr_type, count, multicast_mask, scope, relaxed, result_type)


def _arrive_tx(builder, mnemonic, addr, txcount, addr_type, predicate, multicast_mask, scope, relaxed, result_type):
    types = [addr_type, int32] + ([int32] if multicast_mask else []) + ([int1] if predicate else [])
    text = (f"nvvm.mbarrier.{mnemonic} {addr}, {txcount}" + (f", predicate = {predicate}" if predicate else "")
            + _opt([("multicast_mask", multicast_mask)]) + _scope(scope, relaxed) + f" : {_types(types)}" + _arrow(result_type))
    types = (result_type,) if result_type else ()
    return typed_results(builder.create(text, results=len(types)), types)


def mbarrier_arrive_expect_tx(builder, addr, txcount, addr_type=SHARED, *, predicate=None, multicast_mask=None,
                              scope: MemScopeKind | None = None,
                              relaxed=False, result_type=int64):
    """nvvm.mbarrier.arrive.expect_tx: arrive and expect `txcount` (i32) bytes of transactions; with a predicate there is
    no result (pass result_type=None)."""
    return _arrive_tx(builder, "arrive.expect_tx", addr, txcount, addr_type, predicate, multicast_mask, scope, relaxed,
                      result_type)


def mbarrier_arrive_drop_expect_tx(builder, addr, txcount, addr_type=SHARED, *, multicast_mask=None, scope: MemScopeKind | None = None,
                                   relaxed=False, result_type=int64):
    return _arrive_tx(builder, "arrive_drop.expect_tx", addr, txcount, addr_type, None, multicast_mask, scope, relaxed,
                      result_type)


def mbarrier_arrive_nocomplete(builder, addr, count, addr_type=SHARED):
    name = builder.create(f"nvvm.mbarrier.arrive.nocomplete {addr}, {count} : {addr_type}, i32 -> i64")
    return Value(name, int64)


def mbarrier_arrive_drop_nocomplete(builder, addr, count, addr_type=SHARED):
    name = builder.create(f"nvvm.mbarrier.arrive_drop.nocomplete {addr}, {count} : {addr_type}, i32 -> i64")
    return Value(name, int64)


def _tx(builder, mnemonic, addr, txcount, addr_type, multicast_mask, scope):
    types = [addr_type, int32] + ([int32] if multicast_mask else [])
    return builder.create(f"nvvm.mbarrier.{mnemonic} {addr}, {txcount}" + _opt([("multicast_mask", multicast_mask)])
                          + _scope(scope) + f" : {_types(types)}", results=0)


def mbarrier_expect_tx(builder, addr, txcount, addr_type=SHARED, *, multicast_mask=None, scope: MemScopeKind | None = None):
    return _tx(builder, "expect_tx", addr, txcount, addr_type, multicast_mask, scope)


def mbarrier_complete_tx(builder, addr, txcount, addr_type=SHARED, *, multicast_mask=None, scope: MemScopeKind | None = None):
    return _tx(builder, "complete_tx", addr, txcount, addr_type, multicast_mask, scope)


def mbarrier_test_wait(builder, addr, state_or_phase, addr_type=SHARED, state_type=int64, *,
                       scope: MemScopeKind | None = None, relaxed=False):
    """nvvm.mbarrier.test.wait for the i64 state (or the i32 phase parity); returns i1."""
    name = builder.create(f"nvvm.mbarrier.test.wait {addr}, {state_or_phase}{_scope(scope, relaxed)} : {addr_type}, "
                          f"{state_type} -> i1")
    return Value(name, int1)


def mbarrier_try_wait(builder, addr, state_or_phase, addr_type=SHARED, state_type=int64, *, ticks=None,
                      scope: MemScopeKind | None = None,
                      relaxed=False):
    types = [addr_type, state_type] + ([int32] if ticks else [])
    name = builder.create(f"nvvm.mbarrier.try_wait {addr}, {state_or_phase}" + (f", {ticks}" if ticks else "")
                          + f"{_scope(scope, relaxed)} : {_types(types)} -> i1")
    return Value(name, int1)


def mbarrier_try_wait_parity(builder, addr, phase, ticks, addr_type=SHARED):
    """nvvm.mbarrier.try_wait.parity: loop until the phase of parity `phase` (i32) completes, `ticks` (i32) per try."""
    return builder.create(f"nvvm.mbarrier.try_wait.parity {addr}, {phase}, {ticks} : {addr_type}, i32, i32", results=0)


# --- asynchronous copies and stores ------------------------------------------------------------------------------------

def cp_async_shared_global(builder, dst, src, size, cache: LoadCacheModifierKind, *, cp_size=None):
    """nvvm.cp.async.shared.global (cp.async) of `size` (4, 8, 16) bytes; cache ca / cg; cp_size: the i32 bytes read."""
    types = [SHARED, GLOBAL] + ([int32] if cp_size else [])
    return builder.create(f"nvvm.cp.async.shared.global {dst}, {src}, {size}, cache = {cache}" + (f", {cp_size}" if cp_size else "")
                          + f" : {_types(types)}", results=0)


def cp_async_wait_group(builder, n):
    return builder.create(f"nvvm.cp.async.wait.group {n}", results=0)


def cp_async_mbarrier_arrive(builder, addr, addr_type=SHARED, *, noinc=False):
    return builder.create(f"nvvm.cp.async.mbarrier.arrive {addr}{_opt([('noinc', _true(noinc))])} : {addr_type}", results=0)


def cp_async_bulk_wait_group(builder, group, *, read=False):
    return builder.create(f"nvvm.cp.async.bulk.wait_group {group}" + (" read" if read else ""), results=0)


def cp_async_bulk_shared_cluster_global(builder, dst, src, mbar, size, *, multicast_mask=None, l2_cache_hint=None,
                                        dst_type=SHARED_CLUSTER):
    """nvvm.cp.async.bulk.shared.cluster.global of `size` (i32) bytes from global `src`, completing on `mbar`."""
    return builder.create(f"nvvm.cp.async.bulk.shared.cluster.global {dst}, {src}, {mbar}, {size}"
                          + _opt([("multicast_mask", multicast_mask), ("l2_cache_hint", l2_cache_hint)])
                          + f" : {dst_type}, {GLOBAL}", results=0)


def cp_async_bulk_shared_cluster_shared_cta(builder, dst, src, mbar, size):
    return builder.create(f"nvvm.cp.async.bulk.shared.cluster.shared.cta {dst}, {src}, {mbar}, {size} : {SHARED_CLUSTER}, "
                          f"{SHARED}", results=0)


def cp_async_bulk_global_shared_cta(builder, dst, src, size, *, l2_cache_hint=None, byte_mask=None):
    return builder.create(f"nvvm.cp.async.bulk.global.shared.cta {dst}, {src}, {size}"
                          + _opt([("l2_cache_hint", l2_cache_hint), ("byte_mask", byte_mask)]) + f" : {GLOBAL}, {SHARED}",
                          results=0)


def cp_async_bulk_prefetch(builder, src, size, *, l2_cache_hint=None):
    return builder.create(f"nvvm.cp.async.bulk.prefetch {src}, {size}{_opt([('l2_cache_hint', l2_cache_hint)])} : {GLOBAL}",
                          results=0)


def _box(coordinates):
    coordinates = tuple(coordinates)
    return f"box[{_ssa(coordinates)}]"


def _list(keyword, values):
    return f" {keyword}[{_ssa(values)}]" if values else ""


def cp_async_bulk_tensor_shared_cluster_global(builder, dst, tma_descriptor, mbar, coordinates, *, im2col_offsets=(),
                                               multicast_mask=None, l2_cache_hint=None, predicate=None, mode=None,
                                               cta_only=False, group: CTAGroup | None = None, dst_type=SHARED_CLUSTER):
    """nvvm.cp.async.bulk.tensor.shared.cluster.global (TMA load) of the box at `coordinates` (i32); mode tile / im2col /
    im2col_w / im2col_w_128 / tile_gather4, group cta_1 / cta_2."""
    im2col_offsets = tuple(im2col_offsets)
    text = (f"nvvm.cp.async.bulk.tensor.shared.cluster.global {dst}, {tma_descriptor}, {mbar}, {_box(coordinates)}"
            + _list("im2col", im2col_offsets)
            + _opt([("multicast_mask", multicast_mask), ("l2_cache_hint", l2_cache_hint), ("predicate", predicate),
                    ("mode", mode), ("cta_only", _true(cta_only)), ("group", CTAGroup(group) if group is not None else None)])
            + f" : {dst_type}, {PTR}")
    return builder.create(text, results=0)


def cp_async_bulk_tensor_prefetch(builder, tma_descriptor, coordinates, *, im2col_offsets=(), l2_cache_hint=None, mode=None):
    im2col_offsets = tuple(im2col_offsets)
    text = (f"nvvm.cp.async.bulk.tensor.prefetch {tma_descriptor}, {_box(coordinates)}" + _list("im2col", im2col_offsets)
            + _opt([("l2_cache_hint", l2_cache_hint), ("mode", mode)]) + f" : {PTR}")
    return builder.create(text, results=0)


def cp_async_bulk_tensor_global_shared_cta(builder, tma_descriptor, src, coordinates, *, l2_cache_hint=None, predicate=None,
                                           mode=None):
    """nvvm.cp.async.bulk.tensor.global.shared.cta (TMA store) of the shared `src` to the box at `coordinates`."""
    text = (f"nvvm.cp.async.bulk.tensor.global.shared.cta {tma_descriptor}, {src}, {_box(coordinates)}"
            + _opt([("l2_cache_hint", l2_cache_hint), ("predicate", predicate), ("mode", mode)]) + f" : {PTR}, {SHARED}")
    return builder.create(text, results=0)


def _override_lists(tensor_size, lower_stride, upper_stride):
    tensor_size, lower_stride = tuple(tensor_size), tuple(lower_stride)
    return (_list("tensor_size", tensor_size) + _list("lower_stride", lower_stride)
            + (f" upper_stride[{upper_stride}]" if upper_stride else ""))


def cp_async_bulk_tensor_global_shared_cta_override(builder, tma_descriptor, src, override_addr, coordinates, *,
                                                    tensor_size=(), lower_stride=(), upper_stride=None, l2_cache_hint=None,
                                                    mode=None):
    """The TMA store with the tensor's global address replaced by `override_addr` (!llvm.ptr<1>)."""
    text = (f"nvvm.cp.async.bulk.tensor.global.shared.cta.override {tma_descriptor}, {src}, {override_addr}, {_box(coordinates)}"
            + _override_lists(tensor_size, lower_stride, upper_stride)
            + _opt([("l2_cache_hint", l2_cache_hint), ("mode", mode)]) + f" : {PTR}, {SHARED}, {GLOBAL}")
    return builder.create(text, results=0)


def cp_async_bulk_tensor_reduce(builder, tma_descriptor, src, coordinates, reduction, *, l2_cache_hint=None, mode=None,
                                tma_type=PTR):
    """nvvm.cp.async.bulk.tensor.reduce: reduction add / min / max / inc / dec / and / or / xor into the box."""
    text = (f"nvvm.cp.async.bulk.tensor.reduce {tma_descriptor}, {src}, {_box(coordinates)}"
            + _opt([("l2_cache_hint", l2_cache_hint)]) + f", reduction = {reduction}" + _opt([("mode", mode)])
            + f" : {tma_type}, {SHARED}")
    return builder.create(text, results=0)


def cp_async_bulk_tensor_reduce_override(builder, tma_descriptor, src, override_addr, coordinates, reduction, *,
                                         tensor_size=(), lower_stride=(), upper_stride=None, l2_cache_hint=None, mode=None):
    text = (f"nvvm.cp.async.bulk.tensor.reduce.override {tma_descriptor}, {src}, {override_addr}, {_box(coordinates)}"
            + _override_lists(tensor_size, lower_stride, upper_stride) + _opt([("l2_cache_hint", l2_cache_hint)])
            + f", reduction = {reduction}" + _opt([("mode", mode)]) + f" : {PTR}, {SHARED}, {GLOBAL}")
    return builder.create(text, results=0)


def st_bulk(builder, addr, size, addr_type=PTR, size_type=int64, *, init=None):
    """nvvm.st.bulk: `size` bytes at `addr` set to `init` (0, the default)."""
    return builder.create(f"nvvm.st.bulk {addr}, size = {size}" + (f", init = {init}" if init is not None else "")
                          + f" : {addr_type}, {size_type}", results=0)


def store_async_global(builder, addr, value, scope: MemScopeKind, value_type=int32, *, multimem=False, mmio=False):
    """nvvm.store.async.global (st.async) of `value` to the global `addr` at scope gpu / sys."""
    return builder.create(f"nvvm.store.async.global {addr}, {value} scope = {scope}"
                          + _opt([("multimem", _true(multimem)), ("mmio", _true(mmio))]) + f" : {GLOBAL}, {value_type}",
                          results=0)


def store_async_shared(builder, addr, value, mbarrier, value_type=int32):
    """nvvm.store.async.shared (st.async) of `value` to the shared::cluster `addr`, completing on `mbarrier`."""
    return builder.create(f"nvvm.store.async.shared {addr}, {value}, mbarrier = {mbarrier} : {SHARED_CLUSTER}, {value_type}, "
                          f"{SHARED_CLUSTER}", results=0)


def prefetch(builder, addr, addr_type=PTR,
             *, level: PrefetchCacheLevel | None = None, uniform=False, tensormap=False, in_param_space=False,
             evict_priority=None, predicate=None):
    """nvvm.prefetch: level L1 / L2 (uniform: prefetchu), tensormap (in_param_space), evict_priority evict_last /
    evict_normal."""
    text = "nvvm.prefetch "
    if level:
        text += f"level = {level}" + (" uniform" if uniform else "") + ", "
    if tensormap:
        text += "tensormap" + (" in_param_space" if in_param_space else "") + ", "
    if evict_priority:
        text += f"evict_priority = {evict_priority}, "
    types = [addr_type] + ([int1] if predicate else [])
    text += addr + (f", predicate = {predicate}" if predicate else "") + f" : {_types(types)}"
    return builder.create(text, results=0)


def prefetch_valid_addr(builder, level: PrefetchCacheLevel, addr, addr_type=PTR):
    return builder.create(f"nvvm.prefetch.valid_addr level = {level}, {addr} : {addr_type}", results=0)


def tensormap_replace(builder, field, addr, *, new_value=None, new_value_type=None, new_value_attr=None, ord=None):  # noqa: A002
    """nvvm.tensormap.replace of `field` (global_address, rank, box_dim, elemtype, ...) of the tensor map at the global
    `addr` with the SSA `new_value` (typed new_value_type) or the attribute `new_value_attr`; ord: the dimension."""
    if (new_value is None) == (new_value_attr is None):
        raise ValueError("nvvm.tensormap.replace requires exactly one SSA or attribute value")
    if (new_value is None) != (new_value_type is None):
        raise ValueError("nvvm.tensormap.replace requires an explicit type only for an SSA value")
    index = f"[{ord}]" if ord is not None else ""
    value = new_value_attr if new_value_attr is not None else new_value
    types = [GLOBAL] + ([new_value_type] if new_value is not None else [])
    return builder.create(f"nvvm.tensormap.replace field = {field}{index}, new_value = {value} in {addr} : {_types(types)}",
                          results=0)


def clusterlaunchcontrol_try_cancel(builder, smem_address, mbarrier, *, multicast=False):
    return builder.create("nvvm.clusterlaunchcontrol.try.cancel " + ("multicast, " if multicast else "")
                          + f"{smem_address}, {mbarrier}", results=0)


def clusterlaunchcontrol_query_cancel(builder, query, try_cancel_response, result_type=None):
    """nvvm.clusterlaunchcontrol.query.cancel of the i128 response: query is_canceled (i1) / get_first_cta_id_{x,y,z}."""
    result_type = result_type or (int1 if query == "is_canceled" else int32)
    name = builder.create(f"nvvm.clusterlaunchcontrol.query.cancel query = {query}, {try_cancel_response} : {result_type}")
    return Value(name, result_type)


# --- matrix ops (ldmatrix, mma.sync, wmma, wgmma, sparse) ----------------------------------------------------------------

def ldmatrix(builder, ptr, num, layout: MMALayout, shape, element_type: LdStMatrixEltType, result_type):
    """nvvm.ldmatrix of `num` matrices of `shape` (m, n) from the shared `ptr`; layout row / col, element_type b16 / b8 /
    b8x16.b6x16_p32 / b8x16.b4x16_p64."""
    name = builder.create(f"nvvm.ldmatrix {ptr}, num = {num}, layout = <{layout}>, shape = {_shape(shape, 'mn')}, "
                          f"element_type = <{element_type}> : ({SHARED}) -> {result_type}")
    return Value(name, result_type)


def stmatrix(builder, ptr, sources, layout: MMALayout, shape, element_type: LdStMatrixEltType):
    """nvvm.stmatrix of the i32 registers `sources` to the shared `ptr`."""
    return builder.create(f"nvvm.stmatrix {ptr}, {_ssa(sources)} layout = <{layout}>, shape = {_shape(shape, 'mn')}, "
                          f"element_type = <{element_type}> : {_types([SHARED] + [int32] * len(sources))}", results=0)


def movmatrix(builder, src, shape, element_type, *, layout=None):
    name = builder.create(f"nvvm.movmatrix {src}, shape = {_shape(shape, 'mn')}, element_type = <{element_type}>"
                          + (f", layout = <{layout}>" if layout else "") + " : i32")
    return Value(name, int32)


def _properties(entries):
    """The `, `-separated `key = value` list of the mma custom printers (a None value is skipped, a True one is a unit)."""
    shown = [k if v is True else f"{k} = {v}" for k, v in entries if v is not None and v is not False]
    return " " + ", ".join(shown) if shown else ""


def _check_mma_fragments(a, b, c):
    for label, values in (("A", a), ("B", b), ("C", c)):
        if not values or isinstance(values, str):
            raise ValueError(f"nvvm.mma requires a register sequence for {label}")


def _fragments(*named):
    return "".join(f" {name}[{_ssa(values)}]" for name, values in named)


def mma_sync(builder, a, b, c, a_type, b_type, c_type, result_type, shape, layout_a: MMALayout, layout_b: MMALayout, *, b1_op=None,
             int_overflow=None, a_ptx_type: MMATypes | None = None, b_ptx_type: MMATypes | None = None):
    """nvvm.mma.sync of the register fragments a, b, c (lists of SSA values; *_type: the type of each register) into
    result_type (!llvm.struct<...>); shape (m, n, k), layout row / col; a_ptx_type / b_ptx_type (s8, e4m3, ...) only where
    the register type does not determine it."""
    _check_mma_fragments(a, b, c)
    text = ("nvvm.mma.sync" + "".join(f" {n}[{_ssa(v)}] " for n, v in (("A", a), ("B", b), ("C", c)))
            + _properties([("shape", _shape(shape)), ("b1_op", b1_op), ("int_overflow", int_overflow), ("layout_a", layout_a),
                           ("layout_b", layout_b), ("multiplicand_a_ptx_type", a_ptx_type),
                           ("multiplicand_b_ptx_type", b_ptx_type)])
            + f" : ({a_type}, {b_type}, {c_type}) -> {result_type}")
    return Value(builder.create(text), result_type)


def mma_sp_sync(builder, a, b, c, sparse_metadata, selector, a_type, b_type, c_type, result_type, shape, *, int_overflow=None,
                a_ptx_type=None, b_ptx_type=None, ordered_metadata=False, kind=None):
    """nvvm.mma.sp.sync: mma.sync with a 2:4 sparse A described by `sparse_metadata` (i32) and `selector` (i32)."""
    _check_mma_fragments(a, b, c)
    text = ("nvvm.mma.sp.sync" + _fragments(("A", a), ("B", b), ("C", c), ("sparseMetadata", [sparse_metadata]),
                                            ("selector", [selector]))
            + _properties([("shape", _shape(shape)), ("int_overflow", int_overflow), ("multiplicand_a_ptx_type", a_ptx_type),
                           ("multiplicand_b_ptx_type", b_ptx_type), ("ordered_metadata", ordered_metadata), ("kind", kind)])
            + f" : ({a_type}, {b_type}, {c_type}) -> {result_type}")
    return Value(builder.create(text), result_type)


def mma_block_scale(builder, a, b, c, scale_a, scale_b, a_type, b_type, c_type, result_type, shape, scale_vec_size,
                    block_scale_format, kind, *, a_ptx_type=None, b_ptx_type=None):
    """nvvm.mma.block_scale: mma.sync scaled by scale_a / scale_b, each (data i32, byte id i16, thread id i16); scale_vec_size
    x1 / x2 / x4, block_scale_format ue8m0 / ue4m3, kind mxf8f6f4 / mxf4 / mxf4nvf4."""
    _check_mma_fragments(a, b, c)
    for scale in (scale_a, scale_b):
        check_operands("nvvm.mma scale", scale, (int32, int16, int16))
    text = ("nvvm.mma.block_scale" + _fragments(("A", a), ("B", b), ("C", c), ("scaleA", scale_a), ("scaleB", scale_b))
            + _properties([("shape", _shape(shape)), ("multiplicand_a_ptx_type", a_ptx_type),
                           ("multiplicand_b_ptx_type", b_ptx_type), ("scale_vec_size", scale_vec_size),
                           ("block_scale_format", block_scale_format), ("kind", kind)])
            + f" : ({a_type}, {b_type}, {c_type}) -> {result_type}")
    return Value(builder.create(text), result_type)


def mma_sp_block_scale(builder, a, b, c, sparse_metadata, selector, scale_a, scale_b, a_type, b_type, c_type, result_type,
                       shape, scale_vec_size, block_scale_format, kind, *, a_ptx_type=None, b_ptx_type=None):
    """nvvm.mma.sp.block_scale: the sparse mma.block_scale (ordered metadata, which the op requires)."""
    _check_mma_fragments(a, b, c)
    for scale in (scale_a, scale_b):
        check_operands("nvvm.mma scale", scale, (int32, int16, int16))
    text = ("nvvm.mma.sp.block_scale"
            + _fragments(("A", a), ("B", b), ("C", c), ("sparseMetadata", [sparse_metadata]), ("selector", [selector]),
                         ("scaleA", scale_a), ("scaleB", scale_b))
            + _properties([("shape", _shape(shape)), ("multiplicand_a_ptx_type", a_ptx_type),
                           ("multiplicand_b_ptx_type", b_ptx_type), ("ordered_metadata", True),
                           ("scale_vec_size", scale_vec_size), ("block_scale_format", block_scale_format), ("kind", kind)])
            + f" : ({a_type}, {b_type}, {c_type}) -> {result_type}")
    return Value(builder.create(text), result_type)


def wmma_load(builder, ptr, stride, m, n, k, layout, element_type, fragment, result_type, ptr_type=PTR):
    """nvvm.wmma.load of the fragment a / b / c of an m x n x k wmma from `ptr` with the i32 `stride`."""
    matrix_shape((m, n, k), 3)
    name = builder.create(f"nvvm.wmma.load {ptr}, {stride}, m = {m}, n = {n}, k = {k}, layout = <{layout}>, "
                          f"element_type = <{element_type}>, fragment = {fragment} : ({ptr_type}) -> {result_type}")
    return Value(name, result_type)


def wmma_mma(builder, args, arg_types, result_type, m, n, k, layout_a, layout_b, element_type_a, element_type_b):
    """nvvm.wmma.mma of the A, B, C fragment registers `args` (typed arg_types) into result_type."""
    matrix_shape((m, n, k), 3)
    check_operands("nvvm.wmma.mma", args, arg_types)
    name = builder.create(f"nvvm.wmma.mma {_ssa(args)} m = {m}, n = {n}, k = {k}, layout_a = <{layout_a}>, "
                          f"layout_b = <{layout_b}>, element_type_a = <{element_type_a}>, element_type_b = <{element_type_b}> : "
                          f"({_types(arg_types)}) -> {result_type}")
    return Value(name, result_type)


def wmma_store(builder, ptr, stride, args, arg_types, m, n, k, layout, element_type, ptr_type=PTR):
    matrix_shape((m, n, k), 3)
    check_operands("nvvm.wmma.store", args, arg_types)
    return builder.create(f"nvvm.wmma.store {ptr}, {stride}, {_ssa(args)} m = {m}, n = {n}, k = {k}, layout = <{layout}>, "
                          f"element_type = <{element_type}> : {ptr_type}, {_types(arg_types)}", results=0)


def wgmma_mma_async(builder, descriptor_a, descriptor_b, inouts, inouts_type, shape, type_d, scale_d, type_a, scale_a,
                    layout_a, type_b, scale_b, layout_b, *, satfinite=False):
    """nvvm.wgmma.mma_async: inouts + A * B for the warpgroup, A / B given by their i64 descriptors; type_* f16 / bf16 /
    tf32 / e4m3 / e5m2 / s8 / u8 / b1 (D f32 / f16 / s32), scale_d zero / one, scale_a / scale_b one / neg, layout row / col."""
    sat = ", <satfinite>" if satfinite else ""
    name = builder.create(f"nvvm.wgmma.mma_async {descriptor_a}, {descriptor_b}, {inouts}, {_shape(shape)}, "
                          f"D[<{type_d}>, <{scale_d}>{sat}], A[<{type_a}>, <{scale_a}>, <{layout_a}>], "
                          f"B[<{type_b}>, <{scale_b}>, <{layout_b}>] : {inouts_type} -> {inouts_type}")
    return Value(name, inouts_type)


def wgmma_wait_group_sync_aligned(builder, group):
    return builder.create(f"nvvm.wgmma.wait.group.sync.aligned {group}", results=0)


def sparse_compress(builder, sp_desc, data, idx_size, data_type, metadata_type, compressed_type):
    """nvvm.sparse.compress of `data` with the i32 sparsity descriptor; returns (metadata, compressed data)."""
    name = builder.create(f"nvvm.sparse.compress {sp_desc}, {data} idx_size = {idx_size} : i32, {data_type} -> "
                          f"{metadata_type}, {compressed_type}", results=2)
    return typed_results(name, [metadata_type, compressed_type])


def sparse_decompress(builder, metadata, compressed_data, idx_size, num_tgt, metadata_type, compressed_type, result_type):
    name = builder.create(f"nvvm.sparse.decompress {metadata}, {compressed_data} idx_size = {idx_size} num_tgt = {num_tgt} : "
                          f"{metadata_type}, {compressed_type} -> {result_type}")
    return Value(name, result_type)


# --- tcgen05 (tensor memory, sm_100) -------------------------------------------------------------------------------------

def _group(group: CTAGroup | None, comma=True):
    return "" if group is None else f"{', ' if comma else ' '}group = <{CTAGroup(group)}>"


def tcgen05_alloc(builder, addr, n_cols, addr_type=SHARED, *, group: CTAGroup | None = None, exclusive=False):
    """nvvm.tcgen05.alloc of `n_cols` (i32) tensor-memory columns, the address written to `addr`; group cta_1 / cta_2."""
    return builder.create(f"nvvm.tcgen05.alloc {addr}, {n_cols}{_group(group)}" + _opt([("exclusive", _true(exclusive))])
                          + f" : {addr_type}, i32", results=0)


def tcgen05_dealloc(builder, taddr, n_cols, *, group: CTAGroup | None = None, exclusive=False):
    return builder.create(f"nvvm.tcgen05.dealloc {taddr}, {n_cols}{_group(group)}" + _opt([("exclusive", _true(exclusive))])
                          + f" : {TMEM}, i32", results=0)


def tcgen05_relinquish_alloc_permit(builder, *, group: CTAGroup | None = None):
    return builder.create("nvvm.tcgen05.relinquish_alloc_permit" + _group(group, comma=False), results=0)


def tcgen05_shift(builder, taddr, *, group: CTAGroup | None = None):
    return builder.create(f"nvvm.tcgen05.shift {taddr}{_group(group)} : {TMEM}", results=0)


def tcgen05_commit(builder, addr, addr_type=SHARED, *, multicast_mask=None, multicast_mask_type=int16, group: CTAGroup | None = None,
                   smem_a_read=False):
    """nvvm.tcgen05.commit of the prior tcgen05 ops to the mbarrier at `addr`; multicast_mask: an i16 / i32 SSA value."""
    types = [addr_type] + ([multicast_mask_type] if multicast_mask else [])
    return builder.create(f"nvvm.tcgen05.commit {addr}" + (f", multicast_mask = {multicast_mask}" if multicast_mask else "")
                          + _group(group, comma=False) + _opt([("smem_a_read", _true(smem_a_read))])
                          + f" : {_types(types)}",
                          results=0)


def tcgen05_cp(builder, taddr, smem_desc, shape: Tcgen05CpShape,
               *, group: CTAGroup | None = None, multicast: Tcgen05CpMulticast | None = None, source_format: Tcgen05CpSrcFormat | None = None):
    """nvvm.tcgen05.cp from the shared matrix of the i64 descriptor `smem_desc` to tensor memory; shape shape_128x256b /
    shape_4x256b / shape_128x128b / shape_64x128b / shape_32x128b, multicast warpx2_02_13 / warpx2_01_23 / warpx4,
    source_format b6x16_p32 / b4x16_p64."""
    return builder.create(f"nvvm.tcgen05.cp {taddr}, {smem_desc}, shape = {Tcgen05CpShape(shape)}"
                          + _group(group, comma=False)
                          + _opt([("multicast", multicast), ("source_format", _angle(source_format))]),
                          results=0)


def tcgen05_fence(builder, kind: Tcgen05FenceKind):
    """nvvm.tcgen05.fence: kind before / after (thread_sync)."""
    return builder.create(f"nvvm.tcgen05.fence <{Tcgen05FenceKind(kind)}>", results=0)


def tcgen05_wait(builder, kind: Tcgen05WaitKind):
    """nvvm.tcgen05.wait: kind load / store."""
    return builder.create(f"nvvm.tcgen05.wait <{Tcgen05WaitKind(kind)}>", results=0)


def _check_tmem_vector(ty):
    # LLVM requests a fixed lane count for ld/st and silently fixes the width of ld.red.
    if scalable_axes(ty):
        raise TypeError("nvvm.tcgen05 tensor memory requires a fixed-length vector")


def tcgen05_ld(builder, tmem_addr, shape: Tcgen05LdStShape, result_type, *, offset=None, pack=False):
    """nvvm.tcgen05.ld of `result_type` (vector<N x i32>) from tensor memory; shape shape_16x64b / shape_16x128b /
    shape_16x256b / shape_32x32b / shape_16x32bx2 (with the i64 `offset`)."""
    _check_tmem_vector(result_type)
    name = builder.create(f"nvvm.tcgen05.ld {tmem_addr}" + (f", {offset}" if offset else "") + (" pack" if pack else "")
                          + f" shape = {Tcgen05LdStShape(shape)} : {result_type}")
    return Value(name, result_type)


def tcgen05_ld_red(builder, op, addr, shape: Tcgen05LdStShape, data_type, red_type=int32, *,
                   offset=None, abs=False, nan=False):  # noqa: A002
    """nvvm.tcgen05.ld.red: the load and its min/max reduction; returns (data, reduced value)."""
    _check_tmem_vector(data_type)
    name = builder.create(f"nvvm.tcgen05.ld.red {op} {addr}" + (f", {offset}" if offset else "") + f" shape = {Tcgen05LdStShape(shape)}"
                          + (" abs" if abs else "") + (" nan" if nan else "") + f" : {data_type}, {red_type}", results=2)
    return typed_results(name, [data_type, red_type])


def tcgen05_st(builder, tmem_addr, val, shape: Tcgen05LdStShape, val_type, *, offset=None, unpack=False):
    _check_tmem_vector(val_type)
    return builder.create(f"nvvm.tcgen05.st {tmem_addr}, {val}" + (f", {offset}" if offset else "") + (" unpack" if unpack else "")
                          + f" shape = {Tcgen05LdStShape(shape)} : {val_type}", results=0)


def tcgen05_mma_smem_desc(builder, start_addr, leading_dim_offset, stride_dim_offset, base_offset, leading_dim_mode,
                          swizzle_mode):
    """nvvm.tcgen05.mma_smem_desc: the i64 shared-memory matrix descriptor (i32, i32, i32, i8, i1, i8 operands)."""
    operands = [start_addr, leading_dim_offset, stride_dim_offset, base_offset, leading_dim_mode, swizzle_mode]
    check_operands("nvvm.tcgen05.mma_smem_desc", operands, (int32, int32, int32, int8, int1, int8))
    name = builder.create(f"nvvm.tcgen05.mma_smem_desc({_ssa(operands)}) : (i32, i32, i32, i8, i1, i8) -> i64")
    return Value(name, int64)


def _mma_types(a_type, extra):
    return f" : ({_types([TMEM, a_type, int64, int32, int1, *extra])})"


def _collectors(collector_a, collector_b):
    return _opt([("collector_a", collector_a), ("collector_b", collector_b)])


def tcgen05_mma(builder, d, a, b, idesc, enable_input_d, kind: Tcgen05MMAKind, cta_group: CTAGroup, a_type=int64, *,
                scale_input_d=None,
                disable_output_lane=None, disable_output_lane_type="vector<4xi32>", collector_a=None, collector_b=None,
                a_shift=False):
    """nvvm.tcgen05.mma: D (tensor memory) = A * B (+ D if enable_input_d); A the i64 descriptor or a tensor-memory
    address (a_type !llvm.ptr<6>), B the i64 descriptor, idesc the i32 instruction descriptor; kind f16 / tf32 / f8f6f4 /
    i8, cta_group cta_1 / cta_2, collector_* discard / lastuse / fill / use; scale_input_d an i64, disable_output_lane a
    vector<4xi32> (cta_1) / vector<8xi32> (cta_2)."""
    extra = ([int64] if scale_input_d else []) + ([disable_output_lane_type] if disable_output_lane else [])
    text = (f"nvvm.tcgen05.mma {_ssa([d, a, b, idesc, enable_input_d])}"
            + _opt([("scale", scale_input_d), ("mask", disable_output_lane)])
            + f", kind = {Tcgen05MMAKind(kind)}, cta_group = <{CTAGroup(cta_group)}>" + _collectors(collector_a, collector_b)
            + (" a_shift" if a_shift else "") + _mma_types(a_type, extra))
    return builder.create(text, results=0)


def tcgen05_mma_sp(builder, d, a, b, idesc, enable_input_d, sparse_metadata, kind: Tcgen05MMAKind,
                   cta_group: CTAGroup, a_type=int64, *,
                   scale_input_d=None, disable_output_lane=None, disable_output_lane_type="vector<4xi32>", collector_a=None,
                   collector_b=None, a_shift=False):
    """nvvm.tcgen05.mma.sp: tcgen05.mma with a sparse A whose metadata is in tensor memory at `sparse_metadata`."""
    extra = [TMEM] + ([int64] if scale_input_d else []) + ([disable_output_lane_type] if disable_output_lane else [])
    text = (f"nvvm.tcgen05.mma.sp {_ssa([d, a, b, idesc, enable_input_d, sparse_metadata])}"
            + _opt([("scale", scale_input_d), ("mask", disable_output_lane)])
            + f", kind = {Tcgen05MMAKind(kind)}, cta_group = <{CTAGroup(cta_group)}>" + _collectors(collector_a, collector_b)
            + (" a_shift" if a_shift else "") + _mma_types(a_type, extra))
    return builder.create(text, results=0)


def tcgen05_mma_block_scale(builder, d, a, b, idesc, enable_input_d, scale_a, scale_b, kind: Tcgen05MMAKind,
                            cta_group: CTAGroup, a_type=int64, *,
                            block_scale: Tcgen05MMABlockScale | None = None, collector_a=None, collector_b=None):
    """nvvm.tcgen05.mma.block_scale: kind mxf8f6f4 / mxf4 / mxf4nvf4, scale_a / scale_b in tensor memory; block_scale
    block16 / block32."""
    text = (f"nvvm.tcgen05.mma.block_scale {_ssa([d, a, b, idesc, enable_input_d, scale_a, scale_b])}, kind = {Tcgen05MMAKind(kind)}, "
            f"cta_group = <{CTAGroup(cta_group)}>" + _opt([("block_scale", block_scale)]) + _collectors(collector_a, collector_b)
            + _mma_types(a_type, [TMEM, TMEM]))
    return builder.create(text, results=0)


def tcgen05_mma_sp_block_scale(builder, d, a, b, idesc, enable_input_d, sparse_metadata, scale_a, scale_b, kind: Tcgen05MMAKind,
                               cta_group: CTAGroup,
                               a_type=int64, *, block_scale: Tcgen05MMABlockScale | None = None, collector_a=None, collector_b=None):
    text = (f"nvvm.tcgen05.mma.sp.block_scale {_ssa([d, a, b, idesc, enable_input_d, sparse_metadata, scale_a, scale_b])}, "
            f"kind = {Tcgen05MMAKind(kind)}, cta_group = <{CTAGroup(cta_group)}>" + _opt([("block_scale", block_scale)])
            + _collectors(collector_a, collector_b) + _mma_types(a_type, [TMEM, TMEM, TMEM]))
    return builder.create(text, results=0)


def tcgen05_mma_ws(builder, d, a, b, idesc, enable_input_d, kind: Tcgen05MMAKind, a_type=int64, *, zero_col_mask=None,
                   collector_b_buffer=None,
                   collector_b=None):
    """nvvm.tcgen05.mma.ws (weight-stationary); zero_col_mask an i64, collector_b_buffer b0 .. b3."""
    extra = [int64] if zero_col_mask else []
    text = (f"nvvm.tcgen05.mma.ws {_ssa([d, a, b, idesc, enable_input_d] + ([zero_col_mask] if zero_col_mask else []))}"
            f" kind = {Tcgen05MMAKind(kind)}" + _opt([("collector_b_buffer", collector_b_buffer), ("collector_b", collector_b)])
            + _mma_types(a_type, extra))
    return builder.create(text, results=0)


def tcgen05_mma_ws_sp(builder, d, a, b, idesc, enable_input_d, sparse_metadata, kind: Tcgen05MMAKind, a_type=int64, *,
                      zero_col_mask=None,
                      collector_b_buffer=None, collector_b=None):
    extra = [TMEM] + ([int64] if zero_col_mask else [])
    operands = [d, a, b, idesc, enable_input_d, sparse_metadata] + ([zero_col_mask] if zero_col_mask else [])
    text = (f"nvvm.tcgen05.mma.ws.sp {_ssa(operands)} kind = {Tcgen05MMAKind(kind)}"
            + _opt([("collector_b_buffer", collector_b_buffer), ("collector_b", collector_b)]) + _mma_types(a_type, extra))
    return builder.create(text, results=0)


def tcgen05_mma_decompress_b(builder, d, a, b, idesc, enable_input_d, decompress_b_metadata, cta_group: CTAGroup, a_type=int64, *,
                             disable_output_lane=None, disable_output_lane_type="vector<4xi32>", collector_a=None,
                             collector_b=None):
    """nvvm.tcgen05.mma.decompress_b: tcgen05.mma with B decompressed by the tensor-memory `decompress_b_metadata`."""
    extra = [TMEM] + ([disable_output_lane_type] if disable_output_lane else [])
    text = (f"nvvm.tcgen05.mma.decompress_b {_ssa([d, a, b, idesc, enable_input_d, decompress_b_metadata])}"
            + (f", mask = {disable_output_lane}" if disable_output_lane else "") + f" cta_group = <{CTAGroup(cta_group)}>"
            + _collectors(collector_a, collector_b) + _mma_types(a_type, extra))
    return builder.create(text, results=0)


def tcgen05_mma_block_scale_decompress_b(builder, d, a, b, idesc, enable_input_d, scale_a, scale_b, decompress_b_metadata,
                                         cta_group: CTAGroup, a_type=int64, *, block_scale: Tcgen05MMABlockScale | None = None, collector_a=None, collector_b=None):
    operands = [d, a, b, idesc, enable_input_d, scale_a, scale_b, decompress_b_metadata]
    text = (f"nvvm.tcgen05.mma.block_scale.decompress_b {_ssa(operands)} cta_group = <{CTAGroup(cta_group)}>"
            + _opt([("block_scale", block_scale)]) + _collectors(collector_a, collector_b) + _mma_types(a_type, [TMEM] * 3))
    return builder.create(text, results=0)


# --- special registers (nvvm.read.ptx.sreg.*) ----------------------------------------------------------------------------

# (register, result type, takes a `range`)
_SREGS = (
    [(f"{r}.{d}", int32, True) for r in ("tid", "ntid", "ctaid", "nctaid", "cluster.ctaid", "cluster.nctaid", "nclusterid",
                                         "clusterid") for d in "xyz"]
    + [(r, int32, True) for r in ("cluster.ctarank", "cluster.nctarank", "gridid", "laneid", "nsmid", "smid", "nwarpid",
                                  "warpid", "warpsize")]
    + [(r, int32, False) for r in ("aggr.smem.size", "dynamic.smem.size", "total.smem.size", "clock", "globaltimer.lo",
                                   *(f"lanemask.{c}" for c in ("eq", "ge", "gt", "le", "lt")),
                                   *(f"envreg{i}" for i in range(32)))]
    + [(r, int64, False) for r in ("clock64", "globaltimer")]
)


def _sreg_builder(register, default_type, ranged):
    mnemonic = f"nvvm.read.ptx.sreg.{register}"

    if ranged:
        def read(builder, ty=default_type, range=None):  # noqa: A002
            if range is not None and len(range) != 2:
                raise ValueError(f"{mnemonic} requires two range bounds")
            shown = f" range <{ty}, {range[0]}, {range[1]}>" if range is not None else ""
            return Value(builder.create(f"{mnemonic}{shown} : {ty}"), ty)
        read.__doc__ = f"{mnemonic} (%{register}); range: the (lo, hi) half-open range of the value, an LLVM range attribute."
    else:
        def read(builder, ty=default_type):
            return Value(builder.create(f"{mnemonic} : {ty}"), ty)
        read.__doc__ = f"{mnemonic} (%{register})."
    read.__name__ = read.__qualname__ = "read_ptx_sreg_" + register.replace(".", "_")
    return read


for _register, _type, _ranged in _SREGS:
    _fn = _sreg_builder(_register, _type, _ranged)
    globals()[_fn.__name__] = _fn
del _register, _type, _ranged, _fn
