"""Typed MLIR constants shared across the regions of one function."""

from functools import cached_property

from aic.core.codegen.dtypes import f32_hex, float32, index, int32, int64
from aic.core.dialects import arith, builtin
from aic.core.ir.builder import OpBuilder


class _ConstantPool(OpBuilder):
    """Emit each typed literal once, in the function's scope, before the body."""

    def __init__(self, parent):
        super().__init__(parent, same_scope=True)
        self._names = {}

    def get(self, value, ty):
        key = (str(value), ty)
        if key not in self._names:
            self._names[key] = arith.const(self, value, ty)
        return self._names[key]


class ConstantBuilderMixin:
    """Create typed literals in the enclosing function's constant pool."""

    @cached_property
    def constants(self):
        return _ConstantPool(self)

    def const(self, value, ty=index):
        return self.constants.get(value, ty)

    def dense(self, value, ty):
        """Pool a vector or tensor constant with a single repeated literal."""
        return self.const(builtin.dense_splat(value), ty)

    def index(self, value):
        return self.const(value, index)

    def i32(self, value):
        return self.const(value, int32)

    def i64(self, value):
        return self.const(value, int64)

    def f32(self, value):
        """An f32 constant: a float is written by its bits (f32_hex), a string (`0.0`, `0xFF800000`) as it is."""
        return self.const(value if isinstance(value, str) else f32_hex(value), float32)
