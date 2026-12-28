"""One builder per operation of the MLIR math dialect (mlir/include/mlir/Dialect/Math/IR/MathOps.td).

Each builder takes the OpBuilder of the region first, appends one op in the op's assembly format and returns the SSA name of
its result (a tuple for sincos). `ty` is the result type, defaulting to f32 for the float ops and i32 for the integer ops.
`fastmath` (and `rounding` on fma) is keyword-only and omitted from the text when unset, as the dialect prints it.
`on(builder)` binds the module to a builder, as in arith.py.
"""

import sys
from enum import StrEnum

from ..dtypes import float32, int32
from ..ir.asm import mask_type
from ..ir.builder import BoundDialect, Value, typed_results


class OpName(StrEnum):
    """Qualified names used to match imported scalar operations."""

    ABSF = "math.absf"
    EXP2 = "math.exp2"
    EXP = "math.exp"
    SQRT = "math.sqrt"
    RSQRT = "math.rsqrt"
    FMA = "math.fma"
    TANH = "math.tanh"


def on(builder):
    """This dialect bound to `builder`: math.on(builder).exp(x) is math.exp(builder, x)."""
    return BoundDialect(sys.modules[__name__], builder)


def _fm(fastmath=None, rounding=None):
    tail = f" {rounding}" if rounding else ""
    return tail + (f" fastmath<{fastmath}>" if fastmath is not None else "")


def _f1(builder, mnemonic, x, ty, fastmath):
    result = mask_type(ty) if mnemonic in ("isfinite", "isinf", "isnan", "isnormal") else ty
    return Value(builder.create(f"math.{mnemonic} {x}{_fm(fastmath)} : {ty}"), result)


def _f2(builder, mnemonic, lhs, rhs, ty, fastmath):
    return Value(builder.create(f"math.{mnemonic} {lhs}, {rhs}{_fm(fastmath)} : {ty}"), ty)


def _i1(builder, mnemonic, x, ty):
    return Value(builder.create(f"math.{mnemonic} {x} : {ty}"), ty)


# --- float unary ---------------------------------------------------------------------------------------------------

def absf(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "absf", x, ty, fastmath)


def acos(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "acos", x, ty, fastmath)


def acosh(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "acosh", x, ty, fastmath)


def asin(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "asin", x, ty, fastmath)


def asinh(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "asinh", x, ty, fastmath)


def atan(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "atan", x, ty, fastmath)


def atanh(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "atanh", x, ty, fastmath)


def cbrt(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "cbrt", x, ty, fastmath)


def ceil(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "ceil", x, ty, fastmath)


def cos(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "cos", x, ty, fastmath)


def cosh(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "cosh", x, ty, fastmath)


def erf(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "erf", x, ty, fastmath)


def erfc(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "erfc", x, ty, fastmath)


def exp(builder, x, ty=float32, fastmath=None):
    """libdevice expf (__nv_expf), what torch computes for a 16-bit tensor."""
    return _f1(builder, "exp", x, ty, fastmath)


def exp2(builder, x, ty=float32, fastmath=None):
    """lowers to the hardware ex2.approx."""
    return _f1(builder, "exp2", x, ty, fastmath)


def expm1(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "expm1", x, ty, fastmath)


def floor(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "floor", x, ty, fastmath)


def log(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "log", x, ty, fastmath)


def log10(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "log10", x, ty, fastmath)


def log1p(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "log1p", x, ty, fastmath)


def log2(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "log2", x, ty, fastmath)


def round(builder, x, ty=float32, fastmath=None):      # noqa: A001  (the op's name)
    return _f1(builder, "round", x, ty, fastmath)


def roundeven(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "roundeven", x, ty, fastmath)


def rsqrt(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "rsqrt", x, ty, fastmath)


def sin(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "sin", x, ty, fastmath)


def sinh(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "sinh", x, ty, fastmath)


def sqrt(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "sqrt", x, ty, fastmath)


def tan(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "tan", x, ty, fastmath)


def tanh(builder, x, ty=float32, fastmath=None):
    """libdevice tanhf, what torch's ::tanh compiles to."""
    return _f1(builder, "tanh", x, ty, fastmath)


def trunc(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "trunc", x, ty, fastmath)


def sincos(builder, x, ty=float32, fastmath=None):
    """two results: the sine and the cosine."""
    return typed_results(builder.create(f"math.sincos {x}{_fm(fastmath)} : {ty}", results=2), (ty, ty))


# --- float classification (the result is i1) -------------------------------------------------------------------------

def isfinite(builder, x, ty=float32, fastmath=None):
    """`ty` is the operand type; the result is i1."""
    return _f1(builder, "isfinite", x, ty, fastmath)


def isinf(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "isinf", x, ty, fastmath)


def isnan(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "isnan", x, ty, fastmath)


def isnormal(builder, x, ty=float32, fastmath=None):
    return _f1(builder, "isnormal", x, ty, fastmath)


# --- float binary and ternary ----------------------------------------------------------------------------------------

def atan2(builder, lhs, rhs, ty=float32, fastmath=None):
    return _f2(builder, "atan2", lhs, rhs, ty, fastmath)


def copysign(builder, lhs, rhs, ty=float32, fastmath=None):
    return _f2(builder, "copysign", lhs, rhs, ty, fastmath)


def powf(builder, lhs, rhs, ty=float32, fastmath=None):
    return _f2(builder, "powf", lhs, rhs, ty, fastmath)


def fpowi(builder, base, power, ty=float32, power_ty=int32, fastmath=None):
    """float base, integer power: prints both operand types."""
    return Value(builder.create(f"math.fpowi {base}, {power}{_fm(fastmath)} : {ty}, {power_ty}"), ty)


def fma(builder, a, b, c, ty=float32, fastmath=None, rounding=None):
    """a * b + c."""
    return Value(builder.create(f"math.fma {a}, {b}, {c}{_fm(fastmath, rounding)} : {ty}"), ty)


def clampf(builder, x, lo, hi, ty=float32, fastmath=None):
    """clampf(x, lo, hi) = maxf(minf(x, hi), lo); poison if lo > hi."""
    return Value(builder.create(f"math.clampf {x} to [{lo}, {hi}]{_fm(fastmath)} : {ty}"), ty)


# --- integer ---------------------------------------------------------------------------------------------------------

def absi(builder, x, ty=int32):
    return _i1(builder, "absi", x, ty)


def ctlz(builder, x, ty=int32):
    return _i1(builder, "ctlz", x, ty)


def cttz(builder, x, ty=int32):
    return _i1(builder, "cttz", x, ty)


def ctpop(builder, x, ty=int32):
    return _i1(builder, "ctpop", x, ty)


def ipowi(builder, lhs, rhs, ty=int32):
    return Value(builder.create(f"math.ipowi {lhs}, {rhs} : {ty}"), ty)
