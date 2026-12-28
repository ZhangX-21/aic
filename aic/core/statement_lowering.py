"""Statement rewrites shared by all hardware targets: they rewrite `prog.stmts` (the statement list of `core.linalg.extract`) at the
statement level and decide nothing about threads, tiles or instructions.

`fuse_elementwise` merges chains of elementwise statements (the intermediate never goes through memory) and recomputes cheap
producers in each reader; `fill_before` finds the `fill c` statement a reduction can take as its start value.
"""

import os

from aic.core.errors import LinalgUnsupported
from aic.core.linalg import Stmt


def resolve_views(prog):
    """Fold read-only slices into base accesses before dependence analysis."""
    if (any(a.is_arg and getattr(a, "view", None) for a in prog.arrays)
            or any(getattr(src, "view", None) for src, _ in prog.copies)):
        raise LinalgUnsupported("a slice view is a graph output")
    for st in prog.stmts:
        if getattr(st.out.array, "view", None):
            raise LinalgUnsupported("statement writes into a slice view")
        if st.out.array is not None and st.out.array.alias_of is not None:
            raise LinalgUnsupported("statement writes into a reshape view")
        for operand in st.ins:
            while getattr(operand.array, "view", None):
                operand.array, offsets = operand.array.view
                operand.off = [operand.offset(i) + offset for i, offset in enumerate(offsets)]
    prog.arrays[:] = [a for a in prog.arrays if not getattr(a, "view", None)]


def plain_operands(st):
    """The statement only touches dense float32 arrays without slice offsets: the only layout the reduction, softmax and
    contraction generators know."""
    return all(o.array is None or (o.array.plain_f32() and not any(o.off or [])) for o in st.ins + [st.out])


def statement_arrays(st):
    arrs = []
    for opd in st.ins + [st.out]:
        if opd.array is not None and opd.array not in arrs:
            arrs.append(opd.array)
    return arrs


def fill_before(prog, i):
    """(index, scalar ssa) of a `fill c` statement whose array is only written by that fill and statement i, else None."""
    st = prog.stmts[i]
    arr = st.out.array
    fills = [j for j in range(i) if prog.stmts[j].out.array is arr]
    if len(fills) != 1:
        return None
    f = prog.stmts[fills[0]]
    if len(f.ins) != 1 or f.ins[0].array is not None or f.out_read or f.body or f.yield_name != f.in_args[0]:
        return None
    for k, o in enumerate(prog.stmts):
        if k not in (fills[0], i) and arr in statement_arrays(o) and (k < i or o.out.array is arr):   # later readers are fine
            return None
    return fills[0], f.ins[0].scalar_ssa


def _fusable(prog, ip, ic, multi=False):
    """Statement ip produces an array that statement ic reads once, element by element, in the same iteration space.
    multi=False: ic is the only reader (the intermediate disappears). multi=True: other readers may exist."""
    P, C = prog.stmts[ip], prog.stmts[ic]
    if getattr(P, "softmax", False) or getattr(C, "softmax", False):
        return None
    if P.ndim != C.ndim or P.bounds != C.bounds or any(i != "parallel" for i in P.iters):
        return None
    if any(i != "parallel" for i in C.iters) and not C.out_read:
        return None
    arr = P.out.array
    if arr is None or arr.is_arg or arr.pinned or P.out_read or P.out.dims != list(range(P.ndim)):
        return None
    if any(arr is src for src, _ in prog.copies):
        return None
    uses = [(j, k) for j, o in enumerate(prog.stmts) for k, opd in enumerate(o.ins) if opd.array is arr]
    mine = [u for u in uses if u[0] == ic]
    if len(mine) != 1 or (not multi and len(uses) != 1) or C.out.array is arr:
        return None
    if any(o.out.array is arr for j, o in enumerate(prog.stmts) if j != ip):
        return None
    k = mine[0][1]
    if C.ins[k].dims != list(range(C.ndim)) or any(C.ins[k].off or []):
        return None
    return k


def inline_pointwise_chain(prog, start):
    """Return an inlined view of a single-use tail, preserving prog for other routes."""
    stmt = prog.stmts[start]
    for j in range(start + 1, len(prog.stmts)):
        k = _fusable(prog, j - 1, j)
        if k is None:
            return None
        stmt = _inline(stmt, prog.stmts[j], k)
    return stmt


def _inline(P, C, k):
    """C with its k-th input (the output of P) replaced by P's own inputs and body"""
    ins = C.ins[:k] + C.ins[k + 1:] + P.ins
    in_args = C.in_args[:k] + C.in_args[k + 1:] + P.in_args
    sub = {C.in_args[k]: P.yield_name}
    body = list(P.body) + [(r, o, [sub.get(x, x) for x in ops], rest) for r, o, ops, rest in C.body]
    return Stmt(C.name, C.ndim, C.bounds, C.iters, ins, C.out, C.out_read, body, sub.get(C.yield_name, C.yield_name),
                in_args, C.out_arg)


_REMAT_MAX_OPS = 12


def _merge_duplicate_operands(st):
    """Operands of one statement that read the same array through the same access become one operand. After a chain is inlined,
    two branches of an expression can both read the producer's array (situ: tanh(g/4) and sigmoid(g) both read the cast of g); with
    two operands the producer counts as read twice by the statement and `_fusable` refuses it, so the f32 copy of g went to memory."""
    seen, ins, args, sub = {}, [], [], {}
    for opd, arg in zip(st.ins, st.in_args):
        if opd.array is not None:
            # Normalize implicit zero offsets, but keep separate slices of the same buffer.
            offsets = tuple(opd.offset(i) for i in range(len(opd.dims)))
            key = (id(opd.array), tuple(opd.dims), offsets)
            if key in seen:
                sub[arg] = seen[key]
                continue
            seen[key] = arg
        ins.append(opd)
        args.append(arg)
    if not sub:
        return
    st.body = [(r, o, [sub.get(x, x) for x in ops], rest) for r, o, ops, rest in st.body]
    st.yield_name = sub.get(st.yield_name, st.yield_name)
    st.ins, st.in_args = ins, args


def fuse_elementwise(prog, *, can_inline=None):
    """Merge chains of elementwise statements into one: the intermediate never goes through memory. A cheap producer
    that several statements read (exp(x - max) feeding both the sum and the division of a softmax) is recomputed in each
    reader instead of being written and read back."""
    if os.environ.get("AIC_FUSE", "1") != "1":
        return
    changed = True
    while changed:
        changed = False
        for st in prog.stmts:
            if all(it == "parallel" for it in st.iters) and not getattr(st, "softmax", False) and not getattr(st, "tag", None):
                _merge_duplicate_operands(st)
        for ic in range(len(prog.stmts)):
            for ip in range(ic):
                k = _fusable(prog, ip, ic)
                if k is None or (can_inline and not can_inline(prog.stmts[ip], prog.stmts[ic])):
                    continue
                prog.stmts[ic] = _inline(prog.stmts[ip], prog.stmts[ic], k)
                prog.arrays.remove(prog.stmts[ip].out.array)
                del prog.stmts[ip]
                changed = True
                break
            if changed:
                break
        if changed or os.environ.get("AIC_REMAT", "1") != "1":
            continue
        for ip, P in enumerate(prog.stmts):
            if P.out.array is None or len(P.body) > _REMAT_MAX_OPS or getattr(P, "softmax", False):
                continue
            arr = P.out.array
            readers = sorted({j for j, o in enumerate(prog.stmts) for opd in o.ins if opd.array is arr})
            if len(readers) < 2 or any(j <= ip for j in readers):
                continue
            ks = [_fusable(prog, ip, j, multi=True) for j in readers]
            if any(k is None for k in ks) or (can_inline and any(not can_inline(P, prog.stmts[j]) for j in readers)):
                continue
            for j, k in zip(readers, ks):
                prog.stmts[j] = _inline(P, prog.stmts[j], k)
            prog.arrays.remove(arr)
            del prog.stmts[ip]
            changed = True
            break
    prog.discard_stale_groups()
