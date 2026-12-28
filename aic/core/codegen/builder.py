"""Backend-independent MLIR builder for typed arguments, constants and structured control flow."""

from aic.core.codegen.constants import ConstantBuilderMixin
from aic.core.dialects import scf
from aic.core.ir.builder import OpBuilder, Value


class CodegenBuilder(OpBuilder, ConstantBuilderMixin):
    """Build a function body with typed arguments, shared constants and nested regions."""

    def __init__(self, args=()):
        super().__init__()
        self._region = None
        self.arg_types = list(args)
        self.args = [Value(self.fresh("arg"), ty) for ty in self.arg_types]

    def body_lines(self):
        """Place cached constants before their uses, including uses inside nested regions."""
        return self.constants.lines + self.lines

    def _insertion_point(self):
        return self._region if self._region is not None else self

    def _inside(self, body):
        """`body(*block_arguments)` as the region body a dialect builder takes: while it runs, ops created through this builder
        go to the region."""
        def region_body(region, *arguments):
            outer = self._region
            self._region = region
            try:
                return body(*arguments)
            finally:
                self._region = outer
        return region_body

    def for_(self, lower, upper, step, body, iter_args=(), ty=None):
        """scf.for (signed bounds); body(iv, *iter values) returns the next iter values. iter_args: (init, type) pairs; ty: the
        bounds' type when not index."""
        return scf.for_(self, lower, upper, step, self._inside(body), iter_args, induction_type=ty)

    def if_(self, condition, then_body, else_body=None, result_types=()):
        """scf.if; then_body() / else_body() return the values of result_types."""
        return scf.if_(self, condition, self._inside(then_body), self._inside(else_body) if else_body else None, result_types)

    def while_(self, before, after, inits=(), result_types=()):
        """scf.while; before(*values) returns (condition, *forwarded): the loop goes on while condition holds, after(*forwarded)
        returns the next values. inits: (value, type) pairs."""
        return scf.while_(self, inits, self._inside(before), self._inside(after), result_types)
