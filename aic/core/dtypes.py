"""Shared MLIR scalar types for AIC builders, importers and code generation."""

# Signless integers
int1 = "i1"
int4 = "i4"
int8 = "i8"
int16 = "i16"
int32 = "i32"
int64 = "i64"
int128 = "i128"

# Builtin floating-point types
float4_e2m1fn = "f4E2M1FN"
float6_e2m3fn = "f6E2M3FN"
float6_e3m2fn = "f6E3M2FN"
float8_e3m4 = "f8E3M4"
float8_e4m3 = "f8E4M3"
float8_e4m3fn = "f8E4M3FN"
float8_e4m3fnuz = "f8E4M3FNUZ"
float8_e4m3b11fnuz = "f8E4M3B11FNUZ"
float8_e5m2 = "f8E5M2"
float8_e5m2fnuz = "f8E5M2FNUZ"
float8_e8m0fnu = "f8E8M0FNU"
float8_e5m3fnu = "f8E5M3FNU"
bfloat16 = "bf16"
float16 = "f16"
tf32 = "tf32"
float32 = "f32"
float64 = "f64"
float80 = "f80"
float128 = "f128"

index = "index"


# Builtin_FloatType and Builtin_CachedFloatType in MLIR BuiltinTypes.td.
FLOAT_WIDTHS = {
    float4_e2m1fn: 4, float6_e2m3fn: 6, float6_e3m2fn: 6, float8_e3m4: 8,
    float8_e4m3: 8, float8_e4m3fn: 8, float8_e4m3fnuz: 8, float8_e4m3b11fnuz: 8,
    float8_e5m2: 8, float8_e5m2fnuz: 8, float8_e8m0fnu: 8, float8_e5m3fnu: 8,
    bfloat16: 16, float16: 16, tf32: 19, float32: 32,
    float64: 64, float80: 80, float128: 128,
}


def check_integer_type(ty):
    """Accept index and signless MLIR integers of any positive width."""
    if ty == index:
        return
    if not isinstance(ty, str) or not ty.startswith("i") or not ty[1:].isdecimal() or int(ty[1:]) == 0:
        raise TypeError(f"Expected a scalar integer or index, got {ty}")
