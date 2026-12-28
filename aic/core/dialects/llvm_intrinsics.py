"""Builders for the LLVM intrinsic ops (third_party/llvm-project/mlir/include/mlir/Dialect/LLVMIR/LLVMIntrinsicOps.td), one per
`llvm.intr.*` op, named after the intrinsic with its dots as underscores: llvm.intr.sadd.with.overflow is sadd_with_overflow,
llvm.intr.experimental.constrained.fadd is experimental_constrained_fadd.

As in llvm.py, `ty` is the type of the operands (f32 for the float ops, i32 for the integer ones), the result has it too unless a
`result_type` is taken, and pointers default to !llvm.ptr. The ops whose td record has no assembly format print in the generic
form, `"llvm.intr.abs"(%x) <{is_int_min_poison = false}> : (i32) -> i32`, which _generic writes.
"""

import sys

from . import llvm
from ..dtypes import check_integer_type, float32, int1, int8, int32, int64
from ..ir import asm
from ..ir.builder import BoundDialect, Value, check_operands, operand_list, typed_results

PTR = "!llvm.ptr"


def on(builder):
    """This dialect bound to `builder`: llvm_intrinsics.on(builder).fma(a, b, c) is llvm_intrinsics.fma(builder, a, b, c)."""
    return BoundDialect(sys.modules[__name__], builder)


def _fastmath(fastmath):
    return f" fastmath<{fastmath}>" if fastmath is not None else ""


def _bool(value):
    return "true" if value else "false"


_INTEGER_OPS = frozenset("""
    bitreverse bswap ctpop clmul pdep pext sadd.sat uadd.sat ssub.sat usub.sat sshl.sat ushl.sat
    smax smin umax umin smulh umulh scmp ucmp fshl fshr abs ctlz cttz
""".split())


_ROUND_TO_INT = frozenset({"lrint", "llrint", "lround", "llround"})


def _numeric_type(name, ty, kind):
    element, dim = llvm._scalar_or_vector(name, ty)
    actual, width = llvm._element_kind(name, element)
    if actual != kind:
        raise TypeError(f"llvm.intr.{name} expected {kind} elements, got {ty}")
    return dim, width


def _check_overload(name, inputs, result, *, constrained=False):
    op = "experimental.constrained." + name if constrained else name
    compare = name in ("scmp", "ucmp")
    dim, _ = _numeric_type(op, inputs[0], "int" if compare or name in _INTEGER_OPS else "float")
    if name in _ROUND_TO_INT or compare:
        out_dim, width = _numeric_type(op, result, "int")
        # LLVMIntrinsicOps.td restricts ordinary llround to scalar inputs too.
        if (constrained or name == "llround") and (dim is not None or out_dim is not None):
            raise TypeError(f"llvm.intr.{op} requires scalar operands and result, got {inputs[0]} to {result}")
        if dim != out_dim:
            raise TypeError(f"llvm.intr.{op} requires matching shapes, got {inputs[0]} to {result}")
        if compare and width < 2:
            raise TypeError(f"llvm.intr.{op} requires an integer result of at least two bits")
    elif name in ("powi", "ldexp"):
        exponent_dim, width = _numeric_type(op, inputs[1], "int")
        if name == "powi" and (exponent_dim is not None or (constrained and width != 32)):
            expected = int32 if constrained else "a scalar integer"
            raise TypeError(f"llvm.intr.{op} exponent must be {expected}, got {inputs[1]}")


def _call(builder, name, operands, operand_types, result_type, fastmath=None):
    """The intrinsics that print as a call: `llvm.intr.fma(%a, %b, %c) fastmath<fast> : (f32, f32, f32) -> f32`."""
    check_operands(f"llvm.intr.{name}", operands, operand_types)
    if name != "vector.repeat":
        _check_overload(name, operand_types, result_type)
    name = builder.create(f"llvm.intr.{name}({', '.join(operands)}){_fastmath(fastmath)} : "
                          f"{asm.functional_type(operand_types, [result_type])}")
    return Value(name, result_type)


def _generic(builder, name, operands, operand_types, result_types=(), properties=None):
    """The generic form; properties: {name: attribute text}, printed sorted by name as the properties dictionary is."""
    check_operands(f"llvm.intr.{name}", operands, operand_types)
    if name in _INTEGER_OPS or name.endswith(".with.overflow") or name.startswith("vector.reduce."):
        _numeric_type(name, operand_types[0], "int")
    props = f" <{{{', '.join(f'{k} = {v}' for k, v in sorted(properties.items()))}}}>" if properties else ""
    names = builder.create(f'"llvm.intr.{name}"({", ".join(operands)}){props} : {asm.functional_type(operand_types, result_types)}',
                          results=len(result_types))
    return typed_results(names, result_types)


def _unqualified(attribute, prefix):
    """An attribute operand the format prints without its dialect prefix: #llvm.di_label<...> as <...> (an alias stays)."""
    return attribute[len(prefix):] if attribute.startswith(prefix + "<") else attribute


def _typed(builder, text, result=True):
    """An op in a declarative format other than the call form; result False for an op without results."""
    return builder.create(text, results=1 if result else 0)


# --- float math (call form, fastmath) ------------------------------------------------------------------------------

def _unary(builder, name, x, ty, fastmath=None):
    return _call(builder, name, [x], [ty], ty, fastmath)


def _binary(builder, name, lhs, rhs, ty, fastmath=None):
    return _call(builder, name, [lhs, rhs], [ty, ty], ty, fastmath)


def acos(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "acos", x, ty, fastmath)


def asin(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "asin", x, ty, fastmath)


def atan(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "atan", x, ty, fastmath)


def cos(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "cos", x, ty, fastmath)


def cosh(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "cosh", x, ty, fastmath)


def exp(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "exp", x, ty, fastmath)


def exp2(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "exp2", x, ty, fastmath)


def exp10(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "exp10", x, ty, fastmath)


def fabs(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "fabs", x, ty, fastmath)


def ceil(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "ceil", x, ty, fastmath)


def floor(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "floor", x, ty, fastmath)


def trunc(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "trunc", x, ty, fastmath)


def log(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "log", x, ty, fastmath)


def log2(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "log2", x, ty, fastmath)


def log10(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "log10", x, ty, fastmath)


def nearbyint(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "nearbyint", x, ty, fastmath)


def rint(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "rint", x, ty, fastmath)


def round(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "round", x, ty, fastmath)


def roundeven(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "roundeven", x, ty, fastmath)


def sin(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "sin", x, ty, fastmath)


def sinh(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "sinh", x, ty, fastmath)


def sqrt(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "sqrt", x, ty, fastmath)


def tan(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "tan", x, ty, fastmath)


def tanh(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "tanh", x, ty, fastmath)


def arithmetic_fence(builder, x, ty=float32):
    """llvm.intr.arithmetic.fence: x, kept out of fast-math reassociation across it."""
    return _unary(builder, "arithmetic.fence", x, ty)


def atan2(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "atan2", lhs, rhs, ty, fastmath)


def copysign(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "copysign", lhs, rhs, ty, fastmath)


def maxnum(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "maxnum", lhs, rhs, ty, fastmath)


def maximumnum(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "maximumnum", lhs, rhs, ty, fastmath)


def maximum(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "maximum", lhs, rhs, ty, fastmath)


def minnum(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "minnum", lhs, rhs, ty, fastmath)


def minimumnum(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "minimumnum", lhs, rhs, ty, fastmath)


def minimum(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "minimum", lhs, rhs, ty, fastmath)


def pow(builder, lhs, rhs, ty=float32, fastmath=None):
    return _binary(builder, "pow", lhs, rhs, ty, fastmath)


def fma(builder, a, b, c, ty=float32, fastmath=None):
    """llvm.intr.fma: a * b + c rounded once."""
    return _call(builder, "fma", [a, b, c], [ty] * 3, ty, fastmath)


def fmuladd(builder, a, b, c, ty=float32, fastmath=None):
    """llvm.intr.fmuladd: a * b + c, fused when the target finds it profitable."""
    return _call(builder, "fmuladd", [a, b, c], [ty] * 3, ty, fastmath)


def ldexp(builder, x, exponent, ty=float32, exponent_type=int32, fastmath=None):
    """llvm.intr.ldexp: x * 2^exponent."""
    return _call(builder, "ldexp", [x, exponent], [ty, exponent_type], ty, fastmath)


def powi(builder, x, power, ty=float32, power_type=int32, fastmath=None):
    return _call(builder, "powi", [x, power], [ty, power_type], ty, fastmath)


def frexp(builder, x, ty=float32, result_type=None, fastmath=None):
    """llvm.intr.frexp: (mantissa, exponent) as !llvm.struct<(ty, i32)>."""
    return _call(builder, "frexp", [x], [ty], result_type or f"!llvm.struct<({ty}, i32)>", fastmath)


def modf(builder, x, ty=float32, result_type=None, fastmath=None):
    """llvm.intr.modf: (fractional part, integral part) as !llvm.struct<(ty, ty)>."""
    return _call(builder, "modf", [x], [ty], result_type or f"!llvm.struct<({ty}, {ty})>", fastmath)


def sincos(builder, x, ty=float32, result_type=None, fastmath=None):
    """llvm.intr.sincos: (sin x, cos x) as !llvm.struct<(ty, ty)>."""
    return _call(builder, "sincos", [x], [ty], result_type or f"!llvm.struct<({ty}, {ty})>", fastmath)


def lrint(builder, x, ty=float32, result_type=int64):
    return _call(builder, "lrint", [x], [ty], result_type)


def llrint(builder, x, ty=float32, result_type=int64):
    return _call(builder, "llrint", [x], [ty], result_type)


def lround(builder, x, ty=float32, result_type=int64):
    return _call(builder, "lround", [x], [ty], result_type)


def llround(builder, x, ty=float32, result_type=int64):
    return _call(builder, "llround", [x], [ty], result_type)


# --- integer bit manipulation and saturating arithmetic (call form) ------------------------------------------------

def bitreverse(builder, x, ty=int32):
    return _unary(builder, "bitreverse", x, ty)


def bswap(builder, x, ty=int32):
    return _unary(builder, "bswap", x, ty)


def ctpop(builder, x, ty=int32):
    return _unary(builder, "ctpop", x, ty)


def clmul(builder, lhs, rhs, ty=int32):
    """llvm.intr.clmul: carry-less multiplication."""
    return _binary(builder, "clmul", lhs, rhs, ty)


def pdep(builder, lhs, rhs, ty=int32):
    return _binary(builder, "pdep", lhs, rhs, ty)


def pext(builder, lhs, rhs, ty=int32):
    return _binary(builder, "pext", lhs, rhs, ty)


def sadd_sat(builder, lhs, rhs, ty=int32):
    return _binary(builder, "sadd.sat", lhs, rhs, ty)


def uadd_sat(builder, lhs, rhs, ty=int32):
    return _binary(builder, "uadd.sat", lhs, rhs, ty)


def ssub_sat(builder, lhs, rhs, ty=int32):
    return _binary(builder, "ssub.sat", lhs, rhs, ty)


def usub_sat(builder, lhs, rhs, ty=int32):
    return _binary(builder, "usub.sat", lhs, rhs, ty)


def sshl_sat(builder, lhs, rhs, ty=int32):
    return _binary(builder, "sshl.sat", lhs, rhs, ty)


def ushl_sat(builder, lhs, rhs, ty=int32):
    return _binary(builder, "ushl.sat", lhs, rhs, ty)


def smax(builder, lhs, rhs, ty=int32):
    return _binary(builder, "smax", lhs, rhs, ty)


def smin(builder, lhs, rhs, ty=int32):
    return _binary(builder, "smin", lhs, rhs, ty)


def umax(builder, lhs, rhs, ty=int32):
    return _binary(builder, "umax", lhs, rhs, ty)


def umin(builder, lhs, rhs, ty=int32):
    return _binary(builder, "umin", lhs, rhs, ty)


def smulh(builder, lhs, rhs, ty=int32):
    """llvm.intr.smulh: the high half of the signed product."""
    return _binary(builder, "smulh", lhs, rhs, ty)


def umulh(builder, lhs, rhs, ty=int32):
    return _binary(builder, "umulh", lhs, rhs, ty)


def scmp(builder, lhs, rhs, ty=int32, result_type=int32):
    """llvm.intr.scmp: -1, 0 or 1 as lhs <, ==, > rhs (signed)."""
    return _call(builder, "scmp", [lhs, rhs], [ty, ty], result_type)


def ucmp(builder, lhs, rhs, ty=int32, result_type=int32):
    return _call(builder, "ucmp", [lhs, rhs], [ty, ty], result_type)


def fshl(builder, a, b, shift, ty=int32):
    """llvm.intr.fshl: the high half of (a:b) << shift (a funnel shift)."""
    return _call(builder, "fshl", [a, b, shift], [ty] * 3, ty)


def fshr(builder, a, b, shift, ty=int32):
    return _call(builder, "fshr", [a, b, shift], [ty] * 3, ty)


# --- integer ops in the generic form -------------------------------------------------------------------------------

def abs(builder, x, ty=int32, is_int_min_poison=False):
    return _generic(builder, "abs", [x], [ty], [ty], {"is_int_min_poison": _bool(is_int_min_poison)})


def ctlz(builder, x, ty=int32, is_zero_poison=False):
    return _generic(builder, "ctlz", [x], [ty], [ty], {"is_zero_poison": _bool(is_zero_poison)})


def cttz(builder, x, ty=int32, is_zero_poison=False):
    return _generic(builder, "cttz", [x], [ty], [ty], {"is_zero_poison": _bool(is_zero_poison)})


def _with_overflow(builder, name, lhs, rhs, ty):
    """(result, overflowed) as !llvm.struct<(ty, i1)>; for a vector ty the flag is the vector of i1 of its shape."""
    flag = asm.mask_type(ty)
    return _generic(builder, name, [lhs, rhs], [ty, ty], [f"!llvm.struct<({ty}, {flag})>"])


def sadd_with_overflow(builder, lhs, rhs, ty=int32):
    return _with_overflow(builder, "sadd.with.overflow", lhs, rhs, ty)


def uadd_with_overflow(builder, lhs, rhs, ty=int32):
    return _with_overflow(builder, "uadd.with.overflow", lhs, rhs, ty)


def ssub_with_overflow(builder, lhs, rhs, ty=int32):
    return _with_overflow(builder, "ssub.with.overflow", lhs, rhs, ty)


def usub_with_overflow(builder, lhs, rhs, ty=int32):
    return _with_overflow(builder, "usub.with.overflow", lhs, rhs, ty)


def smul_with_overflow(builder, lhs, rhs, ty=int32):
    return _with_overflow(builder, "smul.with.overflow", lhs, rhs, ty)


def umul_with_overflow(builder, lhs, rhs, ty=int32):
    return _with_overflow(builder, "umul.with.overflow", lhs, rhs, ty)


def is_constant(builder, value, ty):
    """llvm.intr.is.constant: whether `value` is known constant at compile time (i1)."""
    return _generic(builder, "is.constant", [value], [ty], [int1])


def is_fpclass(builder, x, test, ty=float32, result_type=int1):
    """llvm.intr.is.fpclass: whether x is in the classes of the bit mask `test` (1 snan, 2 qnan, 4 -inf, ...)."""
    dim, _ = _numeric_type("is.fpclass", ty, "float")
    if llvm._scalar_or_vector("is.fpclass", result_type) != (int1, dim):
        raise TypeError(f"llvm.intr.is.fpclass requires {asm.mask_type(ty)}")
    return _generic(builder, "is.fpclass", [x], [ty], [result_type], {"bit": f"{test} : i32"})


def vscale(builder, result_type=int64):
    return _generic(builder, "vscale", [], [], [result_type])


# --- memory --------------------------------------------------------------------------------------------------------

def _transfer(builder, name, dst, src, length, length_type, volatile, dst_type, src_type):
    return _generic(builder, name, [dst, src, length], [dst_type, src_type, length_type], [], {"isVolatile": _bool(volatile)})


def memcpy(builder, dst, src, length, length_type=int64, volatile=False, dst_type=PTR, src_type=PTR):
    return _transfer(builder, "memcpy", dst, src, length, length_type, volatile, dst_type, src_type)


def memmove(builder, dst, src, length, length_type=int64, volatile=False, dst_type=PTR, src_type=PTR):
    return _transfer(builder, "memmove", dst, src, length, length_type, volatile, dst_type, src_type)


def memcpy_inline(builder, dst, src, length, length_type=int64, volatile=False, dst_type=PTR, src_type=PTR):
    """llvm.intr.memcpy.inline: a memcpy of the constant `length` bytes, never a library call."""
    return _generic(builder, "memcpy.inline", [dst, src], [dst_type, src_type], [],
                    {"isVolatile": _bool(volatile), "len": f"{length} : {length_type}"})


def memset(builder, dst, value, length, length_type=int64, volatile=False, dst_type=PTR):
    """llvm.intr.memset: `length` bytes at dst set to the i8 `value`."""
    return _generic(builder, "memset", [dst, value, length], [dst_type, int8, length_type], [], {"isVolatile": _bool(volatile)})


def memset_inline(builder, dst, value, length, length_type=int64, volatile=False, dst_type=PTR):
    return _generic(builder, "memset.inline", [dst, value], [dst_type, int8], [],
                    {"isVolatile": _bool(volatile), "len": f"{length} : {length_type}"})


def prefetch(builder, addr, rw=0, hint=3, cache=1, addr_type=PTR):
    """llvm.intr.prefetch; rw: 0 read / 1 write, hint: locality 0..3, cache: 0 instruction / 1 data."""
    return _generic(builder, "prefetch", [addr], [addr_type], [],
                    {"rw": f"{rw} : i32", "hint": f"{hint} : i32", "cache": f"{cache} : i32"})


def threadlocal_address(builder, global_value, result_type=PTR, global_type=PTR):
    """llvm.intr.threadlocal.address: the address of the thread-local global `global_value` in the current thread."""
    return _generic(builder, "threadlocal.address", [global_value], [global_type], [result_type])


def lifetime_start(builder, ptr, ptr_type=PTR):
    return _typed(builder, f"llvm.intr.lifetime.start {ptr} : {ptr_type}", result=False)


def lifetime_end(builder, ptr, ptr_type=PTR):
    return _typed(builder, f"llvm.intr.lifetime.end {ptr} : {ptr_type}", result=False)


def invariant_start(builder, size, ptr, ptr_type=PTR):
    """llvm.intr.invariant.start: the `size` bytes at ptr do not change until the matching invariant.end."""
    name = builder.create(f"llvm.intr.invariant.start {size}, {ptr} : {ptr_type}")
    return Value(name, PTR)


def invariant_end(builder, start, size, ptr, ptr_type=PTR):
    return _typed(builder, f"llvm.intr.invariant.end {start}, {size}, {ptr} : {ptr_type}", result=False)


def launder_invariant_group(builder, ptr, ptr_type=PTR):
    name = builder.create(f"llvm.intr.launder.invariant.group {ptr} : {ptr_type}")
    return Value(name, ptr_type)


def stacksave(builder, result_type=PTR):
    name = builder.create(f"llvm.intr.stacksave : {result_type}")
    return Value(name, result_type)


def stackrestore(builder, ptr, ptr_type=PTR):
    return _typed(builder, f"llvm.intr.stackrestore {ptr} : {ptr_type}", result=False)


def ptrmask(builder, ptr, mask, mask_type=int64, ptr_type=PTR):
    """llvm.intr.ptrmask: ptr with its address bits outside `mask` cleared."""
    name = builder.create(f"llvm.intr.ptrmask {ptr}, {mask} : {asm.functional_type([ptr_type, mask_type], [ptr_type])}")
    return Value(name, ptr_type)


def _masked_signature(name, ty, mask_type, pointer=None, *, gather=False):
    element, dim = llvm._scalar_or_vector(name, ty)
    # LLVM overloads require one condition bit per lane, including scalable lanes.
    if dim is None or llvm._scalar_or_vector(name, mask_type) != (int1, dim):
        raise TypeError(f"llvm.intr.{name} expected matching vector and i1 mask, got {ty} and {mask_type}")
    if pointer is not None:
        ptr, lanes = llvm._scalar_or_vector(name, pointer)
        if lanes != (dim if gather else None) or llvm._element_kind(name, ptr)[0] != "ptr":
            raise TypeError(f"llvm.intr.{name} incompatible pointer type {pointer} for {ty}")
    return element


def _alignment(alignment):
    asm.check_alignment("llvm.intr.masked", alignment)
    return f", alignment({alignment})" if alignment else ""


def _unit_properties(**units):
    shown = [name for name, on in units.items() if on]
    return f" <{', '.join(shown)}>" if shown else ""


def masked_load(builder, data, mask, result_type, mask_type, pass_thru=None, alignment=None, nontemporal=False, data_type=PTR):
    """llvm.intr.masked.load: the lanes of `mask` loaded from data, the others from pass_thru (or poison)."""
    _masked_signature("masked.load", result_type, mask_type, data_type)
    operands, types = [data, mask], [data_type, mask_type]
    if pass_thru is not None:
        operands, types = operands + [pass_thru], types + [result_type]
    check_operands("llvm.intr.masked.load", operands, types)
    name = builder.create(f"llvm.intr.masked.load({', '.join(operands)}){_alignment(alignment)}"
                           f"{_unit_properties(nontemporal=nontemporal)} : {asm.functional_type(types, [result_type])}")
    return Value(name, result_type)


def masked_store(builder, value, data, mask, value_type, mask_type, alignment=None, nontemporal=False, data_type=PTR):
    _masked_signature("masked.store", value_type, mask_type, data_type)
    return _typed(builder, f"llvm.intr.masked.store({value}, {data}, {mask}){_alignment(alignment)}"
                           f"{_unit_properties(nontemporal=nontemporal)} : {value_type}, {mask_type} into {data_type}", result=False)


def masked_gather(builder, ptrs, mask, result_type, ptrs_type, mask_type, pass_thru=None, alignment=None):
    """llvm.intr.masked.gather: lane i from ptrs[i] where mask[i], from pass_thru (or poison) elsewhere."""
    _masked_signature("masked.gather", result_type, mask_type, ptrs_type, gather=True)
    operands, types = [ptrs, mask], [ptrs_type, mask_type]
    if pass_thru is not None:
        operands, types = operands + [pass_thru], types + [result_type]
    check_operands("llvm.intr.masked.gather", operands, types)
    name = builder.create(f"llvm.intr.masked.gather({', '.join(operands)}){_alignment(alignment)} : "
                           f"{asm.functional_type(types, [result_type])}")
    return Value(name, result_type)


def masked_scatter(builder, value, ptrs, mask, value_type, mask_type, ptrs_type, alignment=None):
    _masked_signature("masked.scatter", value_type, mask_type, ptrs_type, gather=True)
    return _typed(builder, f"llvm.intr.masked.scatter({value}, {ptrs}, {mask}){_alignment(alignment)} : "
                           f"{value_type}, {mask_type} into {ptrs_type}", result=False)


def masked_compressstore(builder, value, ptr, mask, value_type, mask_type, ptr_type=PTR):
    """llvm.intr.masked.compressstore: the lanes of `mask` stored to consecutive addresses from ptr."""
    _masked_signature("masked.compressstore", value_type, mask_type, ptr_type)
    return _generic(builder, "masked.compressstore", [value, ptr, mask], [value_type, ptr_type, mask_type])


def masked_expandload(builder, ptr, mask, pass_thru, mask_type, result_type, ptr_type=PTR):
    _masked_signature("masked.expandload", result_type, mask_type, ptr_type)
    return _generic(builder, "masked.expandload", [ptr, mask, pass_thru], [ptr_type, mask_type, result_type], [result_type])


# --- vectors -------------------------------------------------------------------------------------------------------

def _element(vector_type):
    return asm.element_type(vector_type)


def vector_reduce_fadd(builder, start, vector, vector_type, fastmath=None):
    """llvm.intr.vector.reduce.fadd: start + the sum of the lanes (in order unless fastmath allows reassociation)."""
    ty = _element(vector_type)
    return _call(builder, "vector.reduce.fadd", [start, vector], [ty, vector_type], ty, fastmath)


def vector_reduce_fmul(builder, start, vector, vector_type, fastmath=None):
    ty = _element(vector_type)
    return _call(builder, "vector.reduce.fmul", [start, vector], [ty, vector_type], ty, fastmath)


def _float_reduce(builder, name, vector, vector_type, fastmath):
    return _call(builder, name, [vector], [vector_type], _element(vector_type), fastmath)


def vector_reduce_fmax(builder, vector, vector_type, fastmath=None):
    return _float_reduce(builder, "vector.reduce.fmax", vector, vector_type, fastmath)


def vector_reduce_fmaximum(builder, vector, vector_type, fastmath=None):
    return _float_reduce(builder, "vector.reduce.fmaximum", vector, vector_type, fastmath)


def vector_reduce_fmaximumnum(builder, vector, vector_type, fastmath=None):
    return _float_reduce(builder, "vector.reduce.fmaximumnum", vector, vector_type, fastmath)


def vector_reduce_fmin(builder, vector, vector_type, fastmath=None):
    return _float_reduce(builder, "vector.reduce.fmin", vector, vector_type, fastmath)


def vector_reduce_fminimum(builder, vector, vector_type, fastmath=None):
    return _float_reduce(builder, "vector.reduce.fminimum", vector, vector_type, fastmath)


def vector_reduce_fminimumnum(builder, vector, vector_type, fastmath=None):
    return _float_reduce(builder, "vector.reduce.fminimumnum", vector, vector_type, fastmath)


def _integer_reduce(builder, name, vector, vector_type):
    return _generic(builder, name, [vector], [vector_type], [_element(vector_type)])


def vector_reduce_add(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.add", vector, vector_type)


def vector_reduce_mul(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.mul", vector, vector_type)


def vector_reduce_and(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.and", vector, vector_type)


def vector_reduce_or(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.or", vector, vector_type)


def vector_reduce_xor(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.xor", vector, vector_type)


def vector_reduce_smax(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.smax", vector, vector_type)


def vector_reduce_smin(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.smin", vector, vector_type)


def vector_reduce_umax(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.umax", vector, vector_type)


def vector_reduce_umin(builder, vector, vector_type):
    return _integer_reduce(builder, "vector.reduce.umin", vector, vector_type)


def _subvector(op, outer, inner, position):
    elem, dim = llvm._scalar_or_vector(op, outer)
    other, part = llvm._scalar_or_vector(op, inner)
    if not dim or not part or elem != other or (part.startswith("[") and not dim.startswith("[")):
        raise TypeError(f"llvm.intr.{op} incompatible vectors {outer} and {inner}")
    width = int(part.strip("[]"))
    if type(position) is not int or position < 0 or position % width:
        raise ValueError(f"llvm.intr.{op} position must be a nonnegative multiple of {width}")
    if dim.startswith("[") == part.startswith("[") and position + width > int(dim.strip("[]")):
        raise ValueError(f"llvm.intr.{op} subvector exceeds {outer}")


def vector_extract(builder, source, position, source_type, result_type):
    """llvm.intr.vector.extract: the result_type-sized subvector of source starting at lane `position`."""
    _subvector("vector.extract", source_type, result_type, position)
    name = builder.create(f"llvm.intr.vector.extract {source}[{position}] : {result_type} from {source_type}")
    return Value(name, result_type)


def vector_insert(builder, source, dest, position, source_type, dest_type):
    """llvm.intr.vector.insert: dest with source written over its lanes from `position`."""
    _subvector("vector.insert", dest_type, source_type, position)
    name = builder.create(f"llvm.intr.vector.insert {source}, {dest}[{position}] : {source_type} into {dest_type}")
    return Value(name, dest_type)


def _interleave_type(ty, *, split):
    element, dim = llvm._scalar_or_vector("vector.deinterleave2" if split else "vector.interleave2", ty)
    if not dim or (split and int(dim.strip("[]")) % 2):
        raise TypeError(f"invalid LLVM interleave width {ty}")
    width = int(dim.strip("[]"))
    width = width // 2 if split else width * 2
    lanes = f"[{width}]" if dim.startswith("[") else str(width)
    return element, lanes


def vector_interleave2(builder, lhs, rhs, vector_type, result_type):
    element, lanes = _interleave_type(vector_type, split=False)
    if llvm._scalar_or_vector("vector.interleave2", result_type) != (element, lanes):
        raise TypeError(f"llvm.intr.vector.interleave2 expected vector<{lanes}x{element}>, got {result_type}")
    return _generic(builder, "vector.interleave2", [lhs, rhs], [vector_type, vector_type], [result_type])


def vector_deinterleave2(builder, vector, vector_type, result_type):
    """llvm.intr.vector.deinterleave2: (even lanes, odd lanes) as result_type, an !llvm.struct of two vectors."""
    element, lanes = _interleave_type(vector_type, split=True)
    fields = result_type.rstrip().partition("<")[2].removesuffix(">").strip()
    pair = asm.split_top_level(fields[1:-1]) if fields.startswith("(") and fields.endswith(")") else []
    if (asm.type_name(result_type) != "!llvm.struct" or len(pair) != 2
            or any(llvm._scalar_or_vector("vector.deinterleave2", ty) != (element, lanes) for ty in pair)):
        raise TypeError(f"llvm.intr.vector.deinterleave2 expected a pair of vector<{lanes}x{element}>, got {result_type}")
    return _generic(builder, "vector.deinterleave2", [vector], [vector_type], [result_type])


def vector_repeat(builder, vector, vector_type, result_type):
    element, dim = llvm._scalar_or_vector("vector.repeat", vector_type)
    if not dim or dim.startswith("[") or llvm._scalar_or_vector("vector.repeat", result_type) != (element, f"[{dim}]"):
        raise TypeError(f"llvm.intr.vector.repeat requires fixed to scalable with matching base shape, got {vector_type} to {result_type}")
    return _call(builder, "vector.repeat", [vector], [vector_type], result_type)


def stepvector(builder, result_type):
    """llvm.intr.stepvector: <0, 1, 2, ...> of result_type."""
    dim, width = _numeric_type("stepvector", result_type, "int")
    if dim is None or width < 8:
        raise TypeError("llvm.intr.stepvector requires integer vector elements of at least 8 bits")
    name = builder.create(f"llvm.intr.stepvector : {result_type}")
    return Value(name, result_type)


def get_active_lane_mask(builder, base, n, result_type, base_type=int64, n_type=int64):
    """llvm.intr.get.active.lane.mask: lane i is base + i < n."""
    result, dim = llvm._scalar_or_vector("get.active.lane.mask", result_type)
    if result != int1 or dim is None or base_type != n_type or _numeric_type("get.active.lane.mask", base_type, "int")[0]:
        raise TypeError("llvm.intr.get.active.lane.mask requires equal scalar integers and a vector of i1")
    name = builder.create(f"llvm.intr.get.active.lane.mask {base}, {n} : {base_type}, {n_type} to {result_type}")
    return Value(name, result_type)


# --- vector predication (generic form) -----------------------------------------------------------------------------

def vp_load(builder, ptr, mask, evl, mask_type, result_type, ptr_type=PTR):
    """llvm.intr.vp.load: the first `evl` (i32) lanes of `mask` loaded from ptr."""
    _masked_signature("vp.load", result_type, mask_type, ptr_type)
    return _generic(builder, "vp.load", [ptr, mask, evl], [ptr_type, mask_type, int32], [result_type])


def vp_store(builder, value, ptr, mask, evl, value_type, mask_type, ptr_type=PTR):
    _masked_signature("vp.store", value_type, mask_type, ptr_type)
    return _generic(builder, "vp.store", [value, ptr, mask, evl], [value_type, ptr_type, mask_type, int32])


def experimental_vp_strided_load(builder, ptr, stride, mask, evl, mask_type, result_type, stride_type=int64, ptr_type=PTR):
    _masked_signature("experimental.vp.strided.load", result_type, mask_type, ptr_type)
    check_integer_type(asm.numeric_element(stride_type))
    return _generic(builder, "experimental.vp.strided.load", [ptr, stride, mask, evl], [ptr_type, stride_type, mask_type, int32],
                    [result_type])


def experimental_vp_strided_store(builder, value, ptr, stride, mask, evl, value_type, mask_type, stride_type=int64, ptr_type=PTR):
    _masked_signature("experimental.vp.strided.store", value_type, mask_type, ptr_type)
    check_integer_type(asm.numeric_element(stride_type))
    return _generic(builder, "experimental.vp.strided.store", [value, ptr, stride, mask, evl],
                    [value_type, ptr_type, stride_type, mask_type, int32])


def vp_merge(builder, condition, true_value, false_value, evl, condition_type, ty):
    _masked_signature("vp.merge", ty, condition_type)
    return _generic(builder, "vp.merge", [condition, true_value, false_value, evl], [condition_type, ty, ty, int32], [ty])


def _vp_binary(builder, name, lhs, rhs, mask, evl, ty, mask_type):
    _masked_signature(name, ty, mask_type)
    _numeric_type(name, ty, "int")
    return _generic(builder, name, [lhs, rhs, mask, evl], [ty, ty, mask_type, int32], [ty])


def vp_sdiv(builder, lhs, rhs, mask, evl, ty, mask_type):
    return _vp_binary(builder, "vp.sdiv", lhs, rhs, mask, evl, ty, mask_type)


def vp_udiv(builder, lhs, rhs, mask, evl, ty, mask_type):
    return _vp_binary(builder, "vp.udiv", lhs, rhs, mask, evl, ty, mask_type)


def vp_srem(builder, lhs, rhs, mask, evl, ty, mask_type):
    return _vp_binary(builder, "vp.srem", lhs, rhs, mask, evl, ty, mask_type)


def vp_urem(builder, lhs, rhs, mask, evl, ty, mask_type):
    return _vp_binary(builder, "vp.urem", lhs, rhs, mask, evl, ty, mask_type)


def _vp_reduce(builder, name, start, vector, mask, evl, vector_type, mask_type):
    _masked_signature(name, vector_type, mask_type)
    _numeric_type(name, vector_type, "float" if name.startswith("vp.reduce.f") else "int")
    ty = _element(vector_type)
    return _generic(builder, name, [start, vector, mask, evl], [ty, vector_type, mask_type, int32], [ty])


def vp_reduce_add(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.add", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_mul(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.mul", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_and(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.and", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_or(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.or", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_xor(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.xor", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_smax(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.smax", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_smin(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.smin", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_umax(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.umax", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_umin(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.umin", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_fadd(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.fadd", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_fmul(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.fmul", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_fmax(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.fmax", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_fmin(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.fmin", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_fmaximum(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.fmaximum", start, vector, mask, evl, vector_type, mask_type)


def vp_reduce_fminimum(builder, start, vector, mask, evl, vector_type, mask_type):
    return _vp_reduce(builder, "vp.reduce.fminimum", start, vector, mask, evl, vector_type, mask_type)


# --- matrices ------------------------------------------------------------------------------------------------------

def _matrix(op, ty, rows, columns):
    asm.matrix_shape((rows, columns), 2)
    element, dim = llvm._scalar_or_vector(op, ty)
    if dim != str(rows * columns):
        raise TypeError(f"llvm.intr.{op} expected {rows * columns} fixed lanes, got {ty}")
    return element


def matrix_column_major_load(builder, data, stride, rows, columns, result_type, stride_type=int64, volatile=False, data_type=PTR):
    _matrix("matrix.column.major.load", result_type, rows, columns)
    name = builder.create(f"llvm.intr.matrix.column.major.load {data}, <stride = {stride}>, is_volatile = {_bool(volatile)}, "
                           f"rows = {rows}, columns = {columns} : {result_type} from {data_type} stride {stride_type}")
    return Value(name, result_type)


def matrix_column_major_store(builder, matrix, data, stride, rows, columns, matrix_type, stride_type=int64, volatile=False,
                              data_type=PTR):
    _matrix("matrix.column.major.store", matrix_type, rows, columns)
    return _typed(builder, f"llvm.intr.matrix.column.major.store {matrix}, {data}, <stride = {stride}>, is_volatile = "
                           f"{_bool(volatile)}, rows = {rows}, columns = {columns} : {matrix_type} to {data_type} stride {stride_type}",
                  result=False)


def matrix_multiply(builder, lhs, rhs, lhs_rows, lhs_columns, rhs_columns, lhs_type, rhs_type, result_type):
    lhs_elem = _matrix("matrix.multiply", lhs_type, lhs_rows, lhs_columns)
    rhs_elem = _matrix("matrix.multiply", rhs_type, lhs_columns, rhs_columns)
    out_elem = _matrix("matrix.multiply", result_type, lhs_rows, rhs_columns)
    if lhs_elem != rhs_elem or lhs_elem != out_elem:
        raise TypeError("llvm.intr.matrix.multiply requires matching element types")
    name = builder.create(f"llvm.intr.matrix.multiply {lhs}, {rhs}, lhs_rows = {lhs_rows}, lhs_columns = {lhs_columns}, "
                           f"rhs_columns = {rhs_columns} : ({lhs_type}, {rhs_type}) -> {result_type}")
    return Value(name, result_type)


def matrix_transpose(builder, matrix, rows, columns, matrix_type, result_type):
    element = _matrix("matrix.transpose", matrix_type, rows, columns)
    if _matrix("matrix.transpose", result_type, columns, rows) != element:
        raise TypeError("llvm.intr.matrix.transpose must preserve vector type")
    name = builder.create(f"llvm.intr.matrix.transpose {matrix}, rows = {rows}, columns = {columns} : {matrix_type} into "
                           f"{result_type}")
    return Value(name, result_type)


# --- constrained floating point ------------------------------------------------------------------------------------
# rounding: tonearest / downward / upward / towardzero / tonearestaway / dynamic; exception: ignore / maytrap / strict.

def _constrained(builder, name, operands, ty, exception, rounding=None, result_type=None, fastmath=None, predicate=None,
                 exponent_type=None):
    op = f"llvm.intr.experimental.constrained.{name}"
    input_types = [ty, exponent_type] if exponent_type else [ty] * len(operands)
    check_operands(op, operands, input_types)
    if name in ("fpext", "fptrunc", "fptosi", "fptoui", "sitofp", "uitofp"):
        llvm._require_cast(name, ty, result_type)
    else:
        _check_overload(name, input_types, result_type, constrained=True)
    if exception not in ("ignore", "maytrap", "strict"):
        raise ValueError(f"{op} invalid exception behavior {exception}")
    if rounding is not None and rounding not in ("tonearest", "downward", "upward", "towardzero", "tonearestaway", "dynamic"):
        raise ValueError(f"{op} invalid rounding mode {rounding}")
    head = f"{predicate} " if predicate else ""
    modes = f" {rounding}" if rounding else ""
    types = asm.functional_type(input_types, [ty]) if exponent_type else (f"{ty} to {result_type}" if result_type else ty)
    result = asm.mask_type(ty) if name in ("fcmp", "fcmps") else result_type or ty
    text = f"{op} {head}{', '.join(operands)}{modes} {exception}{_fastmath(fastmath)} : {types}"
    return Value(builder.create(text), result)


def experimental_constrained_acos(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "acos", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_asin(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "asin", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_atan(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "atan", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_cos(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "cos", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_cosh(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "cosh", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_exp(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "exp", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_exp2(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "exp2", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_log(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "log", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_log2(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "log2", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_log10(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "log10", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_nearbyint(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "nearbyint", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_rint(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "rint", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_sin(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "sin", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_sinh(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "sinh", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_sqrt(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "sqrt", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_tan(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "tan", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_tanh(builder, x, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "tanh", [x], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_ceil(builder, x, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "ceil", [x], ty, exception, fastmath=fastmath)


def experimental_constrained_floor(builder, x, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "floor", [x], ty, exception, fastmath=fastmath)


def experimental_constrained_round(builder, x, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "round", [x], ty, exception, fastmath=fastmath)


def experimental_constrained_roundeven(builder, x, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "roundeven", [x], ty, exception, fastmath=fastmath)


def experimental_constrained_trunc(builder, x, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "trunc", [x], ty, exception, fastmath=fastmath)


def experimental_constrained_fadd(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fadd", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_fsub(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fsub", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_fmul(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fmul", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_fdiv(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fdiv", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_frem(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "frem", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_atan2(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "atan2", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_pow(builder, lhs, rhs, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "pow", [lhs, rhs], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_maxnum(builder, lhs, rhs, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "maxnum", [lhs, rhs], ty, exception, fastmath=fastmath)


def experimental_constrained_maximum(builder, lhs, rhs, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "maximum", [lhs, rhs], ty, exception, fastmath=fastmath)


def experimental_constrained_minnum(builder, lhs, rhs, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "minnum", [lhs, rhs], ty, exception, fastmath=fastmath)


def experimental_constrained_minimum(builder, lhs, rhs, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "minimum", [lhs, rhs], ty, exception, fastmath=fastmath)


def experimental_constrained_fma(builder, a, b, c, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fma", [a, b, c], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_fmuladd(builder, a, b, c, ty=float32, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fmuladd", [a, b, c], ty, exception, rounding, fastmath=fastmath)


def experimental_constrained_ldexp(builder, x, exponent, ty=float32, exponent_type=int32, rounding="tonearest", exception="ignore",
                                   fastmath=None):
    return _constrained(builder, "ldexp", [x, exponent], ty, exception, rounding, fastmath=fastmath,
                        exponent_type=exponent_type)


def experimental_constrained_powi(builder, x, power, ty=float32, power_type=int32, rounding="tonearest", exception="ignore",
                                  fastmath=None):
    return _constrained(builder, "powi", [x, power], ty, exception, rounding, fastmath=fastmath,
                        exponent_type=power_type)


def experimental_constrained_fcmp(builder, predicate, lhs, rhs, ty=float32, exception="ignore", fastmath=None):
    """llvm.intr.experimental.constrained.fcmp: the quiet comparison (fcmps signals on any NaN)."""
    return _constrained(builder, "fcmp", [lhs, rhs], ty, exception, fastmath=fastmath, predicate=predicate)


def experimental_constrained_fcmps(builder, predicate, lhs, rhs, ty=float32, exception="ignore", fastmath=None):
    return _constrained(builder, "fcmps", [lhs, rhs], ty, exception, fastmath=fastmath, predicate=predicate)


def experimental_constrained_fpext(builder, x, ty, result_type, exception="ignore", fastmath=None):
    return _constrained(builder, "fpext", [x], ty, exception, result_type=result_type, fastmath=fastmath)


def experimental_constrained_fptosi(builder, x, ty, result_type, exception="ignore", fastmath=None):
    return _constrained(builder, "fptosi", [x], ty, exception, result_type=result_type, fastmath=fastmath)


def experimental_constrained_fptoui(builder, x, ty, result_type, exception="ignore", fastmath=None):
    return _constrained(builder, "fptoui", [x], ty, exception, result_type=result_type, fastmath=fastmath)


def experimental_constrained_lround(builder, x, ty, result_type, exception="ignore", fastmath=None):
    return _constrained(builder, "lround", [x], ty, exception, result_type=result_type, fastmath=fastmath)


def experimental_constrained_llround(builder, x, ty, result_type, exception="ignore", fastmath=None):
    return _constrained(builder, "llround", [x], ty, exception, result_type=result_type, fastmath=fastmath)


def experimental_constrained_fptrunc(builder, x, ty, result_type, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "fptrunc", [x], ty, exception, rounding, result_type, fastmath)


def experimental_constrained_sitofp(builder, x, ty, result_type, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "sitofp", [x], ty, exception, rounding, result_type, fastmath)


def experimental_constrained_uitofp(builder, x, ty, result_type, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "uitofp", [x], ty, exception, rounding, result_type, fastmath)


def experimental_constrained_lrint(builder, x, ty, result_type, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "lrint", [x], ty, exception, rounding, result_type, fastmath)


def experimental_constrained_llrint(builder, x, ty, result_type, rounding="tonearest", exception="ignore", fastmath=None):
    return _constrained(builder, "llrint", [x], ty, exception, rounding, result_type, fastmath)


# --- hints, annotations, traps -------------------------------------------------------------------------------------

def assume(builder, condition, bundles=()):
    """llvm.intr.assume accepts operand bundles such as ("align", [("%p", PTR), ("%n", int64)])."""
    def bundle(tag, operands):
        shown = operand_list("llvm.intr.assume", operands)
        return f"{asm.string(tag)}({shown})"
    shown = f" [{', '.join(bundle(tag, ops) for tag, ops in bundles)}]" if bundles else ""
    return _typed(builder, f"llvm.intr.assume {condition}{shown} : i1", result=False)


def expect(builder, value, expected, ty=int1):
    """llvm.intr.expect: value, which is most likely `expected`."""
    name = builder.create(f"llvm.intr.expect {value}, {expected} : {ty}")
    return Value(name, ty)


def expect_with_probability(builder, value, expected, probability, ty=int1):
    """probability: the f64 attribute text (`5.000000e-01`)."""
    name = builder.create(f"llvm.intr.expect.with.probability {value}, {expected}, {probability} : {ty}")
    return Value(name, ty)


def ssa_copy(builder, operand, ty):
    name = builder.create(f"llvm.intr.ssa.copy {operand} : {ty}")
    return Value(name, ty)


def fake_use(builder, values):
    """llvm.intr.fake.use: keeps the (ssa, type) `values` alive to here."""
    shown = operand_list("llvm.intr.fake.use", values)
    return builder.create(f"llvm.intr.fake.use {shown}", results=0)


def experimental_noalias_scope_decl(builder, scope):
    """scope: the #llvm.alias_scope attribute text."""
    return _typed(builder, f"llvm.intr.experimental.noalias.scope.decl {_unqualified(scope, '#llvm.alias_scope')}", result=False)


def annotation(builder, value, annotation_string, file_name, line, ty=int32, ptr_type=PTR):
    """llvm.intr.annotation: value, annotated with the global strings at annotation_string / file_name and the i32 `line`."""
    return _generic(builder, "annotation", [value, annotation_string, file_name, line], [ty, ptr_type, ptr_type, int32], [ty])


def ptr_annotation(builder, ptr, annotation_string, file_name, line, attribute, ptr_type=PTR):
    return _generic(builder, "ptr.annotation", [ptr, annotation_string, file_name, line, attribute],
                    [ptr_type, PTR, PTR, int32, PTR], [ptr_type])


def var_annotation(builder, value, annotation_string, file_name, line, attribute):
    return _generic(builder, "var.annotation", [value, annotation_string, file_name, line, attribute], [PTR, PTR, PTR, int32, PTR])


def trap(builder):
    return _typed(builder, "llvm.intr.trap", result=False)


def debugtrap(builder):
    return _typed(builder, "llvm.intr.debugtrap", result=False)


def ubsantrap(builder, failure_kind):
    return _typed(builder, f"llvm.intr.ubsantrap failureKind = {failure_kind}", result=False)


def eh_typeid_for(builder, type_info, result_type=int32, type_info_type=PTR):
    name = builder.create(f"llvm.intr.eh.typeid.for {type_info} : {asm.functional_type([type_info_type], [result_type])}")
    return Value(name, result_type)


# --- variadic arguments --------------------------------------------------------------------------------------------

def vastart(builder, arg_list, arg_list_type=PTR):
    return _typed(builder, f"llvm.intr.vastart {arg_list} : {arg_list_type}", result=False)


def vaend(builder, arg_list, arg_list_type=PTR):
    return _typed(builder, f"llvm.intr.vaend {arg_list} : {arg_list_type}", result=False)


def vacopy(builder, dest_list, src_list, dest_type=PTR, src_type=PTR):
    return _typed(builder, f"llvm.intr.vacopy {src_list} to {dest_list} : {dest_type}, {src_type}", result=False)


# --- debug info ----------------------------------------------------------------------------------------------------

def dbg_declare(builder, address, variable, location_expression=None, address_type=PTR):
    """llvm.intr.dbg.declare: the variable (#llvm.di_local_variable text) lives at `address`."""
    expression = f" {location_expression}" if location_expression else ""
    return _typed(builder, f"llvm.intr.dbg.declare {variable}{expression} = {address} : {address_type}", result=False)


def dbg_value(builder, value, ty, variable, location_expression=None):
    """llvm.intr.dbg.value: the variable (#llvm.di_local_variable text) has `value` from here."""
    expression = f" {location_expression}" if location_expression else ""
    return _typed(builder, f"llvm.intr.dbg.value {variable}{expression} = {value} : {ty}", result=False)


def dbg_label(builder, label):
    """label: the #llvm.di_label attribute text."""
    return _typed(builder, f"llvm.intr.dbg.label {_unqualified(label, '#llvm.di_label')}", result=False)


# --- coroutines ----------------------------------------------------------------------------------------------------

def coro_id(builder, align, promise, coroutine_address, function_addresses, result_type="token"):
    name = builder.create(f"llvm.intr.coro.id {align}, {promise}, {coroutine_address}, {function_addresses} : "
                           f"{asm.functional_type([int32, PTR, PTR, PTR], [result_type])}")
    return Value(name, result_type)


def coro_alloc(builder, coroutine_id, result_type=int1):
    name = builder.create(f"llvm.intr.coro.alloc {coroutine_id} : {asm.functional_type(['token'], [result_type])}")
    return Value(name, result_type)


def coro_size(builder, result_type=int64):
    name = builder.create(f"llvm.intr.coro.size : {result_type}")
    return Value(name, result_type)


def coro_align(builder, result_type=int64):
    name = builder.create(f"llvm.intr.coro.align : {result_type}")
    return Value(name, result_type)


def coro_frame(builder, result_type=PTR):
    name = builder.create(f"llvm.intr.coro.frame : {result_type}")
    return Value(name, result_type)


def coro_noop(builder, result_type=PTR):
    name = builder.create(f"llvm.intr.coro.noop : {result_type}")
    return Value(name, result_type)


def coro_is_in_ramp(builder, result_type=int1):
    name = builder.create(f"llvm.intr.coro.is_in_ramp : {result_type}")
    return Value(name, result_type)


def coro_begin(builder, token, memory, result_type=PTR):
    name = builder.create(f"llvm.intr.coro.begin {token}, {memory} : {asm.functional_type(['token', PTR], [result_type])}")
    return Value(name, result_type)


def coro_save(builder, handle, result_type="token"):
    name = builder.create(f"llvm.intr.coro.save {handle} : {asm.functional_type([PTR], [result_type])}")
    return Value(name, result_type)


def coro_suspend(builder, save, final, result_type=int8):
    name = builder.create(f"llvm.intr.coro.suspend {save}, {final} : {result_type}")
    return Value(name, result_type)


def coro_end(builder, handle, unwind, return_values, result_type=int1):
    name = builder.create(f"llvm.intr.coro.end {handle}, {unwind}, {return_values} : "
                           f"{asm.functional_type([PTR, int1, 'token'], [result_type])}")
    return Value(name, result_type)


def coro_free(builder, coroutine_id, handle, result_type=PTR):
    name = builder.create(f"llvm.intr.coro.free {coroutine_id}, {handle} : {asm.functional_type(['token', PTR], [result_type])}")
    return Value(name, result_type)


def coro_done(builder, handle, result_type=int1):
    name = builder.create(f"llvm.intr.coro.done {handle} : {asm.functional_type([PTR], [result_type])}")
    return Value(name, result_type)


def coro_promise(builder, handle, align, from_promise, result_type=PTR):
    name = builder.create(f"llvm.intr.coro.promise {handle}, {align}, {from_promise} : "
                           f"{asm.functional_type([PTR, int32, int1], [result_type])}")
    return Value(name, result_type)


def coro_resume(builder, handle):
    return _typed(builder, f"llvm.intr.coro.resume {handle} : {PTR}", result=False)


def coro_destroy(builder, handle):
    return _typed(builder, f"llvm.intr.coro.destroy {handle} : {PTR}", result=False)


def coro_dead(builder, handle):
    return _typed(builder, f"llvm.intr.coro.dead {handle} : {PTR}", result=False)


def coro_await_suspend_void(builder, awaiter, frame, wrapper):
    return _typed(builder, f"llvm.intr.coro.await.suspend.void {awaiter}, {frame}, {wrapper} : {PTR}, {PTR}, {PTR}", result=False)


def coro_await_suspend_handle(builder, awaiter, frame, wrapper):
    return _typed(builder, f"llvm.intr.coro.await.suspend.handle {awaiter}, {frame}, {wrapper} : {PTR}, {PTR}, {PTR}", result=False)


def coro_await_suspend_bool(builder, awaiter, frame, wrapper, result_type=int1):
    name = builder.create(f"llvm.intr.coro.await.suspend.bool {awaiter}, {frame}, {wrapper} : "
                           f"{asm.functional_type([PTR, PTR, PTR], [result_type])}")
    return Value(name, result_type)
