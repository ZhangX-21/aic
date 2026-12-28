"""Bind a scheduled CPU Poly program to a destination-passing MLIR function."""

from aic.core.codegen.isl_ast import IslEmitter
from aic.core.codegen.layout import AccessKind, OperandAccess, StatementAccess
from aic.core.dialects import builtin, func, memref
from aic.core.ir.builder import OpBuilder
from aic.core.errors import PolyUnsupported


def _scalar_access(st):
    scalar = OperandAccess(AccessKind.SCALAR)
    constant = OperandAccess(AccessKind.CONSTANT)
    inputs = tuple(constant if op.array is None else scalar for op in st.ins)
    return StatementAccess(1, inputs, scalar)


def emit_function(prog, ast, func_name="main"):
    """Keep buffer bindings local so the same program can be emitted again."""
    body = OpBuilder()
    arguments = dict(prog.func_args)
    body.reserve(arguments)
    body.lines.extend(prog.consts)
    buffers = {}
    for arr in prog.arrays:
        if arr.alias_of is not None or getattr(arr, "view", None):
            raise PolyUnsupported("CPU Poly requires resolved buffer views")
        if arr.ssa is None:
            ty = arr.mr()
            buffers[arr.name] = (memref.alloc(body, ty), ty)
        else:
            buffers[arr.name] = (arr.ssa, arguments[arr.ssa])

    statements = {st.name: (st, _scalar_access(st)) for st in prog.stmts}
    IslEmitter(statements, buffers).emit(body, ast, {})
    for src, dst in prog.copies:
        memref.copy(body, buffers[src.name], (dst, arguments[dst]))

    def define(region):
        func.func(region, func_name, prog.func_args, body.lines, emit_c_interface=True)

    module = OpBuilder()
    builtin.module(module, define)
    return "\n".join(module.lines) + "\n"
