"""Shared state, dtype tables and the linalg text emitter used by every op category of the importer."""

import math
import struct

import torch

from aic.core.codegen import dtypes
from aic.core.dialects import arith, bufferization, builtin, compute, func, linalg, tensor
from aic.core.dialects.affine_map import affine_map, constant, dim, identity_map
from aic.core.ir.builder import OpBuilder, op_lines

_DTYPES = {
    torch.float32: dtypes.float32,
    torch.bfloat16: dtypes.bfloat16,
    torch.float16: dtypes.float16,
    torch.float8_e4m3fn: dtypes.float8_e4m3fn,
    torch.uint8: dtypes.int8,
    torch.int8: dtypes.int8,
    torch.int16: dtypes.int16,
    torch.int32: dtypes.int32,
    torch.int64: dtypes.int64,
    torch.bool: dtypes.int1,
}
HALF_DTYPES = (torch.bfloat16, torch.float16)
_INT_SIGNED = (torch.int8, torch.int16, torch.int32, torch.int64)
NEG_INF = {torch.float32: "0xFF800000", torch.bfloat16: "0xFF80", torch.float16: "0xFC00"}


class UnsupportedOp(Exception):
    pass


def fx_arg(node, index, name, default=None):
    """Read a positional or keyword FX argument without executing the operator."""
    return node.args[index] if index < len(node.args) else node.kwargs.get(name, default)


def tensor_arg(em, node, index, name, *, optional=False):
    value = fx_arg(node, index, name)
    if optional and value is None:
        return None
    tensor = em.vals.get(value) if isinstance(value, torch.fx.Node) else None
    if tensor is None or tensor[1] is None:
        raise UnsupportedOp(f"{node.target} requires a tensor for {name}")
    return tensor


def tensor_tuple(*results):
    """Pack tensor results for the driver's getitem handling."""
    return ("tuple", list(results)), None


def element_type(dtype):
    dtype = dtype or torch.float32
    if dtype not in _DTYPES:
        raise UnsupportedOp(f"dtype {dtype}")
    return _DTYPES[dtype]


def tensor_type(shape, dtype=None):
    """Build a ranked tensor type from a Torch shape and optional dtype."""
    return tensor.ranked_type(shape, element_type(dtype))


def memref_type(shape, dtype=None, strides=None):
    """Convert the Torch dtype before delegating layout formatting to codegen."""
    return dtypes.memref_type(shape, element_type(dtype), strides=strides)


def broadcast_shape(a, b):
    return list(torch.broadcast_shapes(torch.Size(a), torch.Size(b)))


def round_float32(v):
    """v rounded to the nearest float32 (the value an f32 constant of the kernel holds)."""
    return struct.unpack("f", struct.pack("f", float(v)))[0]


def finite_fp32(value):
    return type(value) in (int, float) and abs(value) <= torch.finfo(torch.float32).max and math.isfinite(value)


def float_literal(v):
    return f"{round_float32(v):.9e}"


def node_dtype(node, em, args):
    """Result dtype of the aten op `node`: the fake-tensor metadata torch recorded, else type promotion of the operands."""
    v = node.meta.get("val")
    if isinstance(v, torch.Tensor):
        return v.dtype
    dts = [em.dtype_of(a) for a, _ in args]
    return torch.promote_types(dts[0], dts[-1]) if len(dts) > 1 else (dts[0] if dts else torch.float32)


class ImporterEmitter:
    def __init__(self, graph_dtype=torch.float32, fast_math=False):
        self.graph_dtype = graph_dtype
        self.device = None
        self.fast_math = fast_math
        self.lines = []
        self.n = 0
        self.vals = {}  # fx node -> (ssa name, shape)
        self.dt = {}    # tensor ssa name -> torch dtype (absent: float32)
        self.strided_inputs = set()
        self.output_strides = {}  # SSA results whose physical layout includes singleton axes
        self.gpu = False        # set by the driver: the cuda target

    def dtype_of(self, ssa):
        return self.dt.get(ssa, self.graph_dtype)

    def fresh(self, prefix="v"):
        self.n += 1
        return f"%{prefix}{self.n}"

    def create(self, text, results=1, name_hint=None, region=None, trailer="", other_regions=()):
        """Implement the dialect OpBuilder interface with function-level SSA names."""
        names = [self.fresh(name_hint or "v") for _ in range(results)]
        for line in op_lines(names, text, region, trailer, other_regions):
            self.emit(line)
        return names[0] if results == 1 else tuple(names)

    def emit(self, line):
        self.lines.append("    " + line)

    def module(self, name, arguments):
        builder = OpBuilder()
        body = [line.removeprefix("    ") for line in self.lines]

        def define(region):
            func.func(region, name, arguments, body, emit_c_interface=True)

        builtin.module(builder, define)
        return "\n".join(builder.lines) + "\n"

    def input_tensor(self, argument, shape, dtype):
        result = bufferization.to_tensor(self, argument, tensor_type(shape, dtype))
        self.dt[result] = dtype
        return result

    def empty(self, shape, dtype=None):
        dtype = dtype or self.graph_dtype
        v = tensor.empty(self, tensor_type(shape, dtype))
        self.dt[v] = dtype
        return v

    def elementwise(self, out_shape, operands, body, out_dtype=None, attrs=None, *, native=False):
        """Broadcast operands and preserve the rounding point of each FX node."""
        rank = len(out_shape)
        dtype = out_dtype or self.graph_dtype
        if native and any(self.dtype_of(value) != dtype for value, _ in operands):
            raise UnsupportedOp("native elementwise operands must have the result dtype")
        if dtype not in (torch.float32, *HALF_DTYPES):
            raise UnsupportedOp(f"elementwise result of type {dtype}")
        inputs, maps, types = [], [], []
        for name, shape in operands:
            offset = rank - len(shape)
            exprs = [constant(0) if extent == 1 and out_shape[i] != 1 else dim(i)
                     for i, extent in enumerate(shape, offset)]
            maps.append(affine_map(rank, exprs))
            types.append(self.dtype_of(name))
            inputs.append((name, tensor_type(shape, types[-1])))

        def compute(region, *args):
            values = args[:-1]
            if not native:
                values = [_promote(region, x, dt) for x, dt in zip(values, types, strict=True)]
            result = body(region, *values)
            if not native and dtype in HALF_DTYPES:
                return arith.truncf(region, result, dtypes.float32, element_type(dtype))
            return result

        output = self.empty(out_shape, dtype), tensor_type(out_shape, dtype)
        result = linalg.generic(
            self, inputs, [output], [*maps, identity_map(rank)], linalg.iterator_types(rank),
            compute, attrs=attrs,
        )
        self.dt[result] = dtype
        return result


def _promote(region, value, dtype):
    if dtype is torch.float32:
        return value
    if dtype in HALF_DTYPES:
        convert = arith.extf
    elif dtype in _INT_SIGNED:
        convert = arith.sitofp
    elif dtype is torch.uint8:
        convert = arith.uitofp
    else:
        raise UnsupportedOp(f"elementwise operand of type {dtype}")
    return convert(region, value, value.ty, dtypes.float32)


class Rows(ImporterEmitter):
    def __init__(self, kind, rows):
        super().__init__()
        self.kind = kind
        self.rows = rows
        self.args = []
        self.constants = {}

    def operand(self, shape, dtype=torch.float32, stride=None):
        strides = [stride, 1] if stride and stride != shape[-1] else None
        arg = (self.fresh("in"), memref_type(shape, dtype, strides))
        self.args.append(arg)
        return self.input_tensor(arg, shape, dtype), shape

    def typed(self, pair):
        x, shape = pair
        return x, tensor_type(shape, self.dtype_of(x))

    def map(self, shape, body, dtype=torch.float32, inputs=(), maps=()):
        out = self.empty(shape, dtype), tensor_type(shape, dtype)
        v = linalg.generic(self, [self.typed(x) for x in inputs], [out],
                           [*maps, identity_map(len(shape))], linalg.iterator_types(len(shape)), body)
        self.dt[v] = dtype
        return v, shape

    def region(self, start, suffix, *pairs):
        body = self.lines[start:]
        del self.lines[start:]
        outputs = compute.compute(self, self.kind + suffix, self.kind, body, [self.typed(p) for p in pairs], self.constants)
        for value, (source, _) in zip(outputs, pairs, strict=True):
            self.dt[value] = self.dtype_of(source)
        return [(value, shape) for value, (_, shape) in zip(outputs, pairs, strict=True)]

    def finish(self, start, *pairs):
        for value, shape in self.region(start, "_result", *pairs):
            arg = (self.fresh("out"), memref_type(shape, self.dtype_of(value)))
            self.args.append(arg)
            bufferization.materialize_in_destination(self, self.typed((value, shape)), arg)
        return self.module(self.kind, self.args)

    def columns(self, pair, first, width):
        data = self.typed(pair)

        def read(b, _):
            row, col = linalg.index(b, 0), linalg.index(b, 1)
            x = tensor.extract(b, data, [row, arith.addi(b, col, first)])
            return x if x.ty == dtypes.float32 else arith.extf(b, x, x.ty, dtypes.float32)

        return self.map([self.rows, width], read)


def bf16_matrix(em, pair):
    x, shape = pair
    if len(shape) != 2 or min(shape) <= 0 or em.dtype_of(x) != torch.bfloat16:
        raise UnsupportedOp("expected BF16 rows")
    return shape


def check_rows(em, operand, dtype=torch.float32, *, width=None):
    name, shape = operand
    if (not em.gpu or len(shape) < 2
            or min(shape) <= 0 or (width is not None and shape[-1] != width) or em.dtype_of(name) != dtype):
        raise UnsupportedOp(f"invalid {dtype} row tensor {shape}, requested width {width}")
    return shape


def reference_fma(x, y, z):
    return (x.double() * y.double() + z.double()).float()
