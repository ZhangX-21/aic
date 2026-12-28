"""Match scalar and batched matrix contractions in shared Linalg statements."""

from aic.core.dtypes import float32

from .statement_lowering import fill_before, inline_pointwise_chain, plain_operands


def _pointwise_epilogue(stmt, shape):
    """Dense FP32 writeback with projected row, column or full-matrix reads."""
    if (stmt.captures or stmt.index_axes or stmt.out_read or getattr(stmt, "softmax", False)
            or stmt.iters != ["parallel", "parallel"] or stmt.bounds != shape
            or stmt.out.array is None or stmt.out.array.shape != shape or stmt.out.dims != [0, 1]
            or not plain_operands(stmt)):
        return False
    for operand in stmt.ins:
        if operand.array is None:
            continue
        dims = operand.dims
        if dims not in ([0], [1], [0, 1], [0, ("c", 0)], [("c", 0), 1]):
            return False
        if operand.array.shape != [stmt.bounds[d] if isinstance(d, int) else 1 for d in dims]:
            return False
    return True


def matmul_epilogue_for(prog, i, m):
    """Index of the elementwise statement that can run inside the matmul kernel of contraction i, else None.
    It reads the contraction output (once, same indices) and optionally row / column / full-matrix operands."""
    mm = prog.stmts[i]
    arr = mm.out.array
    if arr.is_arg or arr.pinned or any(arr is src for src, _ in prog.copies) or mm.out.dims != [m["y"], m["x"]]:
        return None
    users = [(j, k) for j, o in enumerate(prog.stmts) for k, opd in enumerate(o.ins) if opd.array is arr]
    if len(users) != 1 or users[0][0] <= i:
        return None
    j, k = users[0]
    stmt = prog.stmts[j]
    if not _pointwise_epilogue(stmt, [mm.bounds[m["y"]], mm.bounds[m["x"]]]):
        return None
    if stmt.out.array is arr or stmt.ins[k].dims != [0, 1]:
        return None
    output = stmt.out.array
    if output.pinned:
        return None
    ins = {id(o.array) for o in stmt.ins if o.array is not None}
    # Moving the writer to the contraction must preserve all intervening reads and writes.
    for other in prog.stmts[i + 1:j]:
        if (other.out.array is output or any(x.array is output for x in other.ins)
                or id(other.out.array) in ins):
            return None
    if not output.is_arg and any(o.out.array is output for t, o in enumerate(prog.stmts) if t != j):
        return None
    return j


def _standalone_tail(prog, axes):
    """Inline a closed linear tail without mutating the original fallback program."""
    if matmul_epilogue_for(prog, 1, axes) != 2:
        return None
    shape = prog.stmts[2].bounds
    if getattr(prog.stmts[2], "tag", None):
        return None
    if any(getattr(st, "tag", None) or not _pointwise_epilogue(st, shape) for st in prog.stmts[3:]):
        return None
    return inline_pointwise_chain(prog, 2)


def epilogue_extras(source, stmt):
    """Stable ABI order after inlining, including repeated uses of the same input."""
    extras = []
    for operand in stmt.ins:
        array = operand.array
        if array is not None and array is not source and array not in extras:
            extras.append(array)
    return extras


def _gemm_axes(prog, imported_root):
    """Recheck the seed. Only a fresh mm/addmm Lower fixes the operand roles."""
    fill, mm = prog.stmts[:2]
    seed = fill_before(prog, 1)
    if (seed is None or prog.float_constants.get(seed[1]) != (float32, 0.0)
            or fill.iters != ["parallel", "parallel"] or fill.out.dims != [0, 1]):
        return None
    if imported_root is not None:
        from .semantics import current_selection

        if not current_selection(prog, imported=True):
            return None
        group, = prog.groups
        if imported_root is not (group.children[0] if group.children else group):
            return None
        if imported_root.origin in ("aten.mm.default", "aten.addmm.default") and mm.ndim == 3:
            return dict(y=0, x=1, k=2, a=0, b=1)
        return None
    return match_contraction(mm)


def _direct_buffers(prog, n_inputs):
    """Dense, single-output Direct ABI. Accept no view, alias or copy."""
    return (len(prog.stmts) >= 2 and len(prog.func_args) == n_inputs + 1 and not prog.copies
            and not any(a.pinned or a.alias_of is not None or hasattr(a, "view") for a in prog.arrays)
            and not any(any(op.off or ()) for st in prog.stmts for op in [*st.ins, st.out])
            and prog.stmts[1].out.array.plain_f32() and prog.stmts[-1].out.array.plain_f32()
            and prog.stmts[-1].out.array.ssa == prog.func_args[-1][0])


def match_standalone_matmul(prog, n_inputs, *, imported_root=None):
    """Bind operands and a closed epilogue before any statement rewrite."""
    if not _direct_buffers(prog, n_inputs):
        return None
    axes = _gemm_axes(prog, imported_root)
    if axes is None:
        return None
    mm = prog.stmts[1]
    operands = [mm.ins[axes[key]].array for key in ("a", "b")]
    epilogue = None
    if len(prog.stmts) > 2:
        epilogue = _standalone_tail(prog, axes)
        if epilogue is None:
            return None
        operands.extend(epilogue_extras(mm.out.array, epilogue))
    positions = prog.argument_indices()
    order = tuple(positions.get(a.ssa) for a in operands)
    if set(order) != set(range(n_inputs)) or any(a.dtype != float32 for a in operands):
        return None
    return mm, axes, order, epilogue


def match_contraction(st):
    """Return dict(y, x, k, a, b) when `st` is a plain matmul-style contraction."""
    if st.ndim != 3 or len(st.ins) != 2 or not st.out_read:
        return None
    if sorted(st.iters) != ["parallel", "parallel", "reduction"]:
        return None
    if any(o.array is None or any(not isinstance(d, int) for d in o.dims) for o in st.ins):
        return None
    if len(st.out.dims) != 2 or not all(isinstance(d, int) for d in st.out.dims):
        return None
    y, x = st.out.dims
    k = next(d for d in range(3) if st.iters[d] == "reduction")
    for ai, bi in ((0, 1), (1, 0)):
        if st.ins[ai].dims == [y, k] and st.ins[bi].dims == [k, x]:
            break
    else:
        return None
    names = [b[1] for b in st.body]
    if names != ["arith.mulf", "arith.addf"]:
        return None
    mul = st.body[0]
    add = st.body[1]
    if set(mul[2]) != set(st.in_args) or set(add[2]) != {st.out_arg, mul[0]}:
        return None
    if st.yield_name != add[0]:
        return None
    return {"y": y, "x": x, "k": k, "a": ai, "b": bi}


def match_batched_contraction(st):
    """dict(batch, y, x, k, a, b) for  C[b,y,x] += A[b,y,k] * B[b,k,x]  (what linalg.batch_matmul generalizes to)."""
    if st.ndim != 4 or len(st.ins) != 2 or not st.out_read:
        return None
    if sorted(st.iters) != ["parallel", "parallel", "parallel", "reduction"]:
        return None
    if any(o.array is None or any(not isinstance(d, int) for d in o.dims) for o in st.ins):
        return None
    if len(st.out.dims) != 3 or not all(isinstance(d, int) for d in st.out.dims):
        return None
    bt, y, x = st.out.dims
    k = next(d for d in range(4) if st.iters[d] == "reduction")
    for ai, bi in ((0, 1), (1, 0)):
        if st.ins[ai].dims == [bt, y, k] and st.ins[bi].dims == [bt, k, x]:
            break
    else:
        return None
    names = [b[1] for b in st.body]
    if names != ["arith.mulf", "arith.addf"]:
        return None
    mul = st.body[0]
    add = st.body[1]
    if set(mul[2]) != set(st.in_args) or set(add[2]) != {st.out_arg, mul[0]} or st.yield_name != add[0]:
        return None
    return {"batch": bt, "y": y, "x": x, "k": k, "a": ai, "b": bi}
