"""One builder per operation of the MLIR arith dialect (mlir/include/mlir/Dialect/Arith/IR/ArithOps.td).

Each builder takes the OpBuilder of the region first, appends one op in the op's assembly format and returns the SSA name of
its result (a tuple for the two-result ops). `ty` is the result type, defaulting to f32 for the float ops and i32 for the
integer ops. The optional attributes (fastmath, rounding mode, overflow flags, exact, nneg) are keyword-only and omitted from
the text when unset, as the dialect prints them. `on(builder)` binds the module to a builder, so a body writes
`arith_ops.addf(a, b)` instead of `arith.addf(builder, a, b)`.

Integer binary operations and cmpi infer the type from either SSA operand when omitted.
Python integers use the resolved type, defaulting to int32 when neither operand is typed.
The math dialect ops (sqrt, exp, ...) are in math.py.
"""

import sys
from enum import StrEnum, auto
from numbers import Integral, Real

from ..dtypes import check_integer_type, float32, index, int1, int32
from ..ir import asm
from ..ir.asm import functional_type, mask_type
from ..ir.builder import BoundDialect, Value, auxiliary_builder, passthrough, typed_results
from .builtin import dense_splat


class OpName(StrEnum):
    """Qualified names used to match imported scalar operations."""

    UITOFP = "arith.uitofp"
    ADDF = "arith.addf"
    SUBF = "arith.subf"
    MULF = "arith.mulf"
    DIVF = "arith.divf"
    NEGF = "arith.negf"
    MAXIMUMF = "arith.maximumf"
    MINIMUMF = "arith.minimumf"
    EXTF = "arith.extf"
    TRUNCF = "arith.truncf"


def binary_float_signature(ty):
    """Generic MLIR signature for an unmodified binary floating-point operation."""
    return "<{fastmath = #arith.fastmath<none>}> : " + functional_type([ty, ty], [ty])


class ICmp(StrEnum):
    """MLIR arith.cmpi predicates. The assembly spelling is the lowercase member name."""

    EQ = auto()
    NE = auto()
    ULT = auto()
    ULE = auto()
    UGT = auto()
    UGE = auto()
    SLT = auto()
    SLE = auto()
    SGT = auto()
    SGE = auto()


class FCmp(StrEnum):
    """MLIR arith.cmpf ordered and unordered predicates."""

    FALSE = auto()
    OEQ = auto()
    OGT = auto()
    OGE = auto()
    OLT = auto()
    OLE = auto()
    ONE = auto()
    ORD = auto()
    UEQ = auto()
    UGT = auto()
    UGE = auto()
    ULT = auto()
    ULE = auto()
    UNE = auto()
    UNO = auto()
    TRUE = auto()


class FastMathFlags(StrEnum):
    AFN = auto()
    CONTRACT = auto()


def unary_float_signature(ty, fastmath):
    """Generic MLIR signature for a unary float op with an explicit fast-math flag."""
    return f"<{{fastmath = #arith.fastmath<{fastmath}>}}> : " + functional_type([ty], [ty])


def enable_contract(signature):
    """Allow contraction on imported ops with an explicit default fast-math attribute."""
    return signature.replace("fastmath<none>", f"fastmath<{FastMathFlags.CONTRACT}>")


def on(builder):
    """This dialect bound to `builder`: arith.on(builder).addf(a, b) is arith.addf(builder, a, b)."""
    return BoundDialect(sys.modules[__name__], builder)


def _attr(fastmath=None, rounding=None, overflow=None, exact=False, nneg=False):
    tail = ""
    if rounding:
        tail += f" {rounding}"
    if fastmath is not None:
        tail += f" fastmath<{fastmath}>"
    if overflow:
        tail += f" overflow<{overflow}>"
    if exact:
        tail += " exact"
    if nneg:
        tail += " nneg"
    return tail


def _unary(builder, mnemonic, x, ty, **attrs):
    return Value(builder.create(f"arith.{mnemonic} {x}{_attr(**attrs)} : {ty}"), ty)


def _integer_operand(builder, value, ty):
    """Resolve an integer literal through the function constant pool when available."""
    if not isinstance(value, Integral):
        return value
    builder = auxiliary_builder(builder)
    if hasattr(builder, "const"):
        if asm.type_name(ty) in ("vector", "tensor"):
            value = _shaped_literal(value, ty)
        return builder.const(value, ty)
    return const(builder, value, ty)


def _integer_operands(builder, lhs, rhs, ty):
    """An explicit type takes precedence over metadata on either SSA operand."""
    if ty is None:
        ty = next((v.ty for v in (lhs, rhs) if isinstance(v, Value)), int32)
    return _integer_operand(builder, lhs, ty), _integer_operand(builder, rhs, ty), ty


def _integer_binary(builder, mnemonic, lhs, rhs, ty, **attrs):
    lhs, rhs, ty = _integer_operands(builder, lhs, rhs, ty)
    return _emit_binary(builder, mnemonic, lhs, rhs, ty, **attrs)


def _emit_binary(builder, mnemonic, lhs, rhs, ty, **attrs):
    return Value(builder.create(f"arith.{mnemonic} {lhs}, {rhs}{_attr(**attrs)} : {ty}"), ty)


def _cast(builder, mnemonic, x, src, dst, **attrs):
    return Value(builder.create(f"arith.{mnemonic} {x}{_attr(**attrs)} : {src} to {dst}"), dst)


# --- constants and selection ---------------------------------------------------------------------------------------

def _literal(value, ty):
    """Print integer and real literals without truncating a real to an integer."""
    if ty == index or ty.startswith("i"):
        if not isinstance(value, Integral):
            raise TypeError(f"arith.constant requires an integer literal for {ty}")
        return int(value)
    if not isinstance(value, Real):
        raise TypeError(f"arith.constant requires a numeric literal for {ty}")
    return float(value)


def _shaped_literal(value, ty):
    """Broadcast a scalar literal or preserve an explicit elements attribute."""
    if isinstance(value, str):
        return value
    return dense_splat(_literal(value, asm.element_type(ty)))


def const(builder, value, ty=float32):
    """Emit a scalar literal, a dense splat or an explicit MLIR attribute."""
    if asm.type_name(ty) in ("vector", "tensor"):
        value = _shaped_literal(value, ty)
    elif not isinstance(value, str):
        value = _literal(value, ty)
    return Value(builder.create(f"arith.constant {value} : {ty}", name_hint="c"), ty)


def select(builder, condition, true_value, false_value, ty=float32, *, condition_ty=None):
    """An omitted condition type denotes scalar i1. Print an explicit scalar or shaped mask type verbatim."""
    types = f"{condition_ty}, {ty}" if condition_ty else ty
    return Value(builder.create(f"arith.select {condition}, {true_value}, {false_value} : {types}"), ty)


# --- integer arithmetic --------------------------------------------------------------------------------------------

def addi(builder, lhs, rhs, ty=None, overflow=None):
    return _integer_binary(builder, "addi", lhs, rhs, ty, overflow=overflow)


def subi(builder, lhs, rhs, ty=None, overflow=None):
    return _integer_binary(builder, "subi", lhs, rhs, ty, overflow=overflow)


def muli(builder, lhs, rhs, ty=None, overflow=None):
    return _integer_binary(builder, "muli", lhs, rhs, ty, overflow=overflow)


def divsi(builder, lhs, rhs, ty=None, exact=False):
    return _integer_binary(builder, "divsi", lhs, rhs, ty, exact=exact)


def divui(builder, lhs, rhs, ty=None, exact=False):
    return _integer_binary(builder, "divui", lhs, rhs, ty, exact=exact)


def ceildivsi(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "ceildivsi", lhs, rhs, ty)


def ceildivui(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "ceildivui", lhs, rhs, ty)


def floordivsi(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "floordivsi", lhs, rhs, ty)


def remsi(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "remsi", lhs, rhs, ty)


def remui(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "remui", lhs, rhs, ty)


def addui_extended(builder, lhs, rhs, sum_ty=int32, overflow_ty=int1):
    """two results: the sum and the overflow bit."""
    names = builder.create(f"arith.addui_extended {lhs}, {rhs} : {sum_ty}, {overflow_ty}", results=2)
    return typed_results(names, (sum_ty, overflow_ty))


def subui_extended(builder, lhs, rhs, diff_ty=int32, borrow_ty=int1):
    """two results: the difference and the borrow bit."""
    names = builder.create(f"arith.subui_extended {lhs}, {rhs} : {diff_ty}, {borrow_ty}", results=2)
    return typed_results(names, (diff_ty, borrow_ty))


def mulsi_extended(builder, lhs, rhs, ty=int32):
    """two results: the low and the high half of the signed product."""
    names = builder.create(f"arith.mulsi_extended {lhs}, {rhs} : {ty}", results=2)
    return typed_results(names, (ty, ty))


def mului_extended(builder, lhs, rhs, ty=int32):
    """two results: the low and the high half of the unsigned product."""
    names = builder.create(f"arith.mului_extended {lhs}, {rhs} : {ty}", results=2)
    return typed_results(names, (ty, ty))


# --- integer bitwise and shifts ------------------------------------------------------------------------------------

def andi(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "andi", lhs, rhs, ty)


def ori(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "ori", lhs, rhs, ty)


def xori(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "xori", lhs, rhs, ty)


def shli(builder, lhs, rhs, ty=None, overflow=None):
    return _integer_binary(builder, "shli", lhs, rhs, ty, overflow=overflow)


def shrsi(builder, lhs, rhs, ty=None, exact=False):
    return _integer_binary(builder, "shrsi", lhs, rhs, ty, exact=exact)


def shrui(builder, lhs, rhs, ty=None, exact=False):
    return _integer_binary(builder, "shrui", lhs, rhs, ty, exact=exact)


# --- integer min / max ---------------------------------------------------------------------------------------------

def maxsi(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "maxsi", lhs, rhs, ty)


def maxui(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "maxui", lhs, rhs, ty)


def minsi(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "minsi", lhs, rhs, ty)


def minui(builder, lhs, rhs, ty=None):
    return _integer_binary(builder, "minui", lhs, rhs, ty)


# --- floating point ------------------------------------------------------------------------------------------------

def negf(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "negf", x, ty, fastmath=fastmath)


def flush_denormals(builder, x, ty=float32, fastmath=None):
    return _unary(builder, "flush_denormals", x, ty, fastmath=fastmath)


def addf(builder, lhs, rhs, ty=float32, fastmath=None, rounding=None):
    return _emit_binary(builder, "addf", lhs, rhs, ty, fastmath=fastmath, rounding=rounding)


def subf(builder, lhs, rhs, ty=float32, fastmath=None, rounding=None):
    return _emit_binary(builder, "subf", lhs, rhs, ty, fastmath=fastmath, rounding=rounding)


def mulf(builder, lhs, rhs, ty=float32, fastmath=None, rounding=None):
    return _emit_binary(builder, "mulf", lhs, rhs, ty, fastmath=fastmath, rounding=rounding)


def divf(builder, lhs, rhs, ty=float32, fastmath=None, rounding=None):
    return _emit_binary(builder, "divf", lhs, rhs, ty, fastmath=fastmath, rounding=rounding)


def remf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "remf", lhs, rhs, ty, fastmath=fastmath)


def maximumf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "maximumf", lhs, rhs, ty, fastmath=fastmath)


def maxnumf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "maxnumf", lhs, rhs, ty, fastmath=fastmath)


def maximumnumf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "maximumnumf", lhs, rhs, ty, fastmath=fastmath)


def minimumf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "minimumf", lhs, rhs, ty, fastmath=fastmath)


def minnumf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "minnumf", lhs, rhs, ty, fastmath=fastmath)


def minimumnumf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _emit_binary(builder, "minimumnumf", lhs, rhs, ty, fastmath=fastmath)


# --- casts ---------------------------------------------------------------------------------------------------------------------

def cast(builder, x, dst, *, src=None):
    """Cast a scalar integer or index, zero-extending wider integers. Raw SSA names require src."""
    if src is None and isinstance(x, Value):
        src = x.ty
    if src is None:
        raise TypeError("An untyped SSA name needs an explicit source type")
    check_integer_type(src)
    check_integer_type(dst)
    if src == dst:
        return passthrough(builder, Value(x, dst))
    if src == index or dst == index:
        return index_cast(builder, x, src, dst)
    if int(src[1:]) < int(dst[1:]):
        return extui(builder, x, src, dst)
    return trunci(builder, x, src, dst)


def extsi(builder, x, src, dst):
    return _cast(builder, "extsi", x, src, dst)


def extui(builder, x, src, dst, nneg=False):
    return _cast(builder, "extui", x, src, dst, nneg=nneg)


def extf(builder, x, src, dst, fastmath=None):
    return _cast(builder, "extf", x, src, dst, fastmath=fastmath)


def trunci(builder, x, src, dst, overflow=None):
    return _cast(builder, "trunci", x, src, dst, overflow=overflow)


def truncf(builder, x, src, dst, fastmath=None, rounding=None):
    return _cast(builder, "truncf", x, src, dst, fastmath=fastmath, rounding=rounding)


def convertf(builder, x, src, dst, fastmath=None, rounding=None):
    """float to float of the same or different width (the typed form of extf / truncf)."""
    return _cast(builder, "convertf", x, src, dst, fastmath=fastmath, rounding=rounding)


def sitofp(builder, x, src, dst):
    return _cast(builder, "sitofp", x, src, dst)


def uitofp(builder, x, src, dst, nneg=False):
    return _cast(builder, "uitofp", x, src, dst, nneg=nneg)


def fptosi(builder, x, src, dst):
    return _cast(builder, "fptosi", x, src, dst)


def fptoui(builder, x, src, dst):
    return _cast(builder, "fptoui", x, src, dst)


def index_cast(builder, x, src, dst):
    return _cast(builder, "index_cast", x, src, dst)


def index_castui(builder, x, src, dst, nneg=False):
    return _cast(builder, "index_castui", x, src, dst, nneg=nneg)


def bitcast(builder, x, src, dst):
    return _cast(builder, "bitcast", x, src, dst)


def scaling_extf(builder, x, scale, src, scale_ty, dst, fastmath=None):
    return Value(builder.create(f"arith.scaling_extf {x}, {scale}{_attr(fastmath=fastmath)} : {src}, {scale_ty} to {dst}"), dst)


def scaling_truncf(builder, x, scale, src, scale_ty, dst, fastmath=None, rounding=None):
    name = builder.create(f"arith.scaling_truncf {x}, {scale}{_attr(fastmath=fastmath, rounding=rounding)} "
                          f": {src}, {scale_ty} to {dst}")
    return Value(name, dst)


# --- comparison ----------------------------------------------------------------------------------------------------------------

def all_of(builder, conditions):
    """Combine optional i1 guards in order. Return None when no guard is present."""
    values = [condition for condition in conditions if condition is not None]
    if len(values) < 2:
        return passthrough(builder, values[0] if values else None)
    result = values[0]
    for condition in values[1:-1]:
        result = andi(auxiliary_builder(builder), result, condition, int1)
    return andi(builder, result, values[-1], int1)


def cmpi(builder, predicate, lhs, rhs, ty=None):
    """Compare integer operands using an ICmp predicate or its MLIR spelling."""
    predicate = ICmp(predicate)
    lhs, rhs, ty = _integer_operands(builder, lhs, rhs, ty)
    name = builder.create(f"arith.cmpi {predicate}, {lhs}, {rhs} : {ty}")
    return Value(name, mask_type(ty))


def cmpf(builder, predicate, lhs, rhs, ty=float32, fastmath=None):
    """predicate: false, oeq, ogt, oge, olt, ole, one, ord, ueq, ugt, uge, ult, ule, une, uno, true."""
    predicate = FCmp(predicate)
    name = builder.create(f"arith.cmpf {predicate}, {lhs}, {rhs}{_attr(fastmath=fastmath)} : {ty}")
    return Value(name, mask_type(ty))


# --- the names the elementwise bodies were first written with (float32, the short form) ----------------------------

def neg(builder, x):
    return negf(builder, x)


def add(builder, lhs, rhs):
    return addf(builder, lhs, rhs)


def sub(builder, lhs, rhs):
    return subf(builder, lhs, rhs)


def mul(builder, lhs, rhs):
    return mulf(builder, lhs, rhs)


def div(builder, lhs, rhs, fast=False):
    """fast=True emits fastmath<fast> (the reciprocal-multiply the fast-math sigmoid uses)."""
    return divf(builder, lhs, rhs, fastmath="fast" if fast else None)


def maximum(builder, lhs, rhs):
    return maximumf(builder, lhs, rhs)
