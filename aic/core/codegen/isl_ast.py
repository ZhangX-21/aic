"""Lower ISL loops, guards and statement instances through the MLIR dialect builders."""

import islpy as isl

from aic.core.codegen.dtypes import index, int1, vector as vector_type
from aic.core.codegen.layout import AccessKind, StatementAccess
from aic.core.codegen.statement import StatementEmitter
from aic.core.dialects import arith, memref, scf, vector
from aic.core.dialects.arith import ICmp
from aic.core.errors import PolyUnsupported
from aic.core.linalg import Stmt

Op = isl.ast_expr_op_type
_BINARY = {
    Op.add: arith.addi,
    Op.sub: arith.subi,
    Op.mul: arith.muli,
    Op.max: arith.maxsi,
    Op.min: arith.minsi,
    Op.fdiv_q: arith.floordivsi,
    Op.pdiv_q: arith.divsi,
    Op.div: arith.divsi,
    Op.pdiv_r: arith.remsi,
    Op.zdiv_r: arith.remsi,
}
_COMPARE = {Op.eq: ICmp.EQ, Op.le: ICmp.SLE, Op.lt: ICmp.SLT, Op.ge: ICmp.SGE, Op.gt: ICmp.SGT}


def _expr(b, expr, env):
    kind = expr.get_type()
    if kind == isl.ast_expr_type.int:
        return arith.const(b, expr.get_val().to_python(), index)
    if kind == isl.ast_expr_type.id:
        return env[expr.get_id().get_name()]
    if kind != isl.ast_expr_type.op:
        raise PolyUnsupported(f"expr type {kind}")
    op = expr.get_op_type()
    args = [_expr(b, expr.get_op_arg(i), env) for i in range(expr.get_op_n_arg())]
    if op in _BINARY:
        result = args[0]
        for rhs in args[1:]:
            result = _BINARY[op](b, result, rhs, index)
        return result
    if op == Op.minus:
        return arith.subi(b, arith.const(b, 0, index), args[0], index)
    if op in _COMPARE:
        return arith.cmpi(b, _COMPARE[op], *args, index)
    if op in (Op.and_, Op.or_):
        combine = arith.andi if op == Op.and_ else arith.ori
        return combine(b, *args, int1)
    raise PolyUnsupported(f"expr op {op}")


class IslEmitter:
    """Share buffer bindings across regions while keeping loop variables local to each body."""

    def __init__(self, statements: dict[str, tuple[Stmt, StatementAccess]], buffers):
        self.statements = statements
        self.buffers = buffers

    def emit(self, b, node, env):
        kind = node.get_type()
        T = isl.ast_node_type
        if kind == T.for_:
            self._loop(b, node, env)
        elif kind == T.if_:
            cond = _expr(b, node.if_get_cond(), env)

            def then_body(region):
                self.emit(region, node.if_get_then_node(), env)

            def else_body(region):
                self.emit(region, node.if_get_else_node(), env)

            scf.if_(b, cond, then_body, else_body if node.if_has_else_node() else None)
        elif kind == T.block:
            children = node.block_get_children()
            for i in range(children.n_ast_node()):
                self.emit(b, children.get_at(i), env)
        elif kind == T.mark:
            self.emit(b, node.mark_get_node(), env)
        elif kind == T.user:
            call = node.user_get_expr()
            name = call.get_op_arg(0).get_id().get_name()
            if name not in self.statements:
                raise PolyUnsupported("ISL statement does not match the access plan")
            st, access = self.statements[name]
            indices = [_expr(b, call.get_op_arg(i + 1), env) for i in range(st.ndim)]
            self._statement(b, st, access, indices)
        else:
            raise PolyUnsupported(f"ast node {kind}")

    def _loop(self, b, node, env):
        iterator = node.for_get_iterator().get_id().get_name()
        cond = node.for_get_cond()
        op = cond.get_op_type()
        if op not in (Op.lt, Op.le) or cond.get_op_arg(0).get_type() != isl.ast_expr_type.id:
            raise PolyUnsupported("loop condition")
        lower = _expr(b, node.for_get_init(), env)
        upper = _expr(b, cond.get_op_arg(1), env)
        if op == Op.le:
            upper = arith.addi(b, upper, 1, index)
        step = _expr(b, node.for_get_inc(), env)

        def body(region, iv):
            self.emit(region, node.for_get_body(), {**env, iterator: iv})

        scf.for_(b, lower, upper, step, body)

    def _statement(self, b, st, access, indices):
        def address(operand):
            offsets = []
            for pos, dim in enumerate(operand.dims):
                offset = operand.offset(pos)
                if isinstance(dim, int):
                    value = indices[dim]
                    if offset:
                        value = arith.addi(b, value, offset, index)
                else:
                    value = arith.const(b, dim[1] + offset, index)
                offsets.append(value)
            return self.buffers[operand.array.name], offsets

        if access.output.kind is AccessKind.VECTOR:
            _vector_statement(b, st, access, address)
            return
        inputs = [
            op.scalar_ssa if mode.kind is AccessKind.CONSTANT else memref.load(b, *address(op))
            for op, mode in zip(st.ins, access.inputs, strict=True)
        ]
        target, offsets = address(st.out)
        accumulator = memref.load(b, target, offsets) if st.out_read else None
        value = StatementEmitter(b, st).emit(inputs, accumulator)
        memref.store(b, value, target, offsets)


def _vector_statement(b, st: Stmt, access: StatementAccess, address):
    """Emit the planned loads and stores without inferring access modes from the statement."""
    width = access.width

    def load(op, mode):
        if mode.kind is AccessKind.CONSTANT:
            return [op.scalar_ssa] * width
        base, offsets = address(op)
        if mode.kind is AccessKind.BROADCAST:
            return [memref.load(b, base, offsets)] * width
        dtype = op.array.dtype
        ty = vector_type(width, dtype)
        packed = vector.load(b, base, offsets, ty, alignment=mode.alignment)
        return [vector.extract(b, packed, [i], ty, dtype) for i in range(width)]

    inputs = [load(op, mode) for op, mode in zip(st.ins, access.inputs, strict=True)]
    accumulators = load(st.out, access.output) if st.out_read else None
    values = StatementEmitter(b, st).emit_lanes(inputs, width, accumulators)
    ty = vector_type(width, st.out.array.dtype)
    result = vector.from_elements(b, values, ty)
    vector.store(b, result, *address(st.out), ty, alignment=access.output.alignment)
