"""Dependency and closure checks for whole operators and statement epilogues."""
import os
from dataclasses import dataclass

from ..core.dtypes import float32
from ..core.statement_lowering import fill_before, plain_operands
from ..core.contraction import matmul_epilogue_for, match_batched_contraction, match_contraction
from .reduce import match_colreduce, match_rowreduce


def softmax_spans(prog):
    """Find closed regions. Tags only partition candidates for the backend."""
    groups = {}
    for st in prog.stmts:
        tag = getattr(st, "tag", None)
        if isinstance(tag, str) and tag.startswith("softmax:"):
            parts = tag.split(":")
            if len(parts) != 3 or not parts[2].isdecimal():
                return
            groups.setdefault(parts[2], []).append((parts[1], st))
    for members in groups.values():
        g = dict(members)
        if len(g) != len(members) or set(g) != {"max", "exp", "sum", "div"}:
            continue
        mx, ex, sm, dv = g["max"], g["exp"], g["sum"], g["div"]
        if not mx.ins or mx.ins[0].array is None:
            continue
        x, e, m, ssum = mx.ins[0].array, ex.out.array, mx.out.array, sm.out.array
        inner = {id(a) for a in (e, m, ssum)}
        live = {id(a) for a in prog.arrays}
        if len(inner) != 3 or not inner.union((id(x), id(dv.out.array))) <= live or None in (e, m, ssum):
            continue
        if any(a.is_arg or a.pinned or a.alias_of is not None or hasattr(a, "view") for a in (e, m, ssum)):
            continue
        if any(id(src) in inner for src, _ in prog.copies):
            continue
        group_ids = {id(t) for t in g.values()}
        if any(id(a.alias_of) in inner or id(getattr(a, "view", (None,))[0]) in inner for a in prog.arrays):
            continue

        def touches(t):
            return (id(t) in group_ids or id(t.out.array) in inner
                    or any(id(v.array) in inner for v in t.ins)
                    or any(id(a) in inner for a in t.captures))
        span = [t for t in prog.stmts if touches(t)]
        # The replacement reads x at the division site. A write between
        # the original max and that site makes this motion invalid.
        span_ids = {id(t) for t in span}
        active = False
        for stmt in prog.stmts:
            if stmt is dv:
                break
            if stmt is mx:
                active = True
            elif active and id(stmt) not in span_ids and stmt.out.array is x:
                break
        if stmt is dv and active:
            yield span, x, dv, inner


def _zero_fill_before(prog, i):
    """Index of a `fill 0.0` statement whose array is only touched by contraction i and that fill, else None."""

    if not (match_contraction(prog.stmts[i]) or (os.environ.get("AIC_TF32", "0") == "1" and match_batched_contraction(prog.stmts[i]))):
        return None
    r = fill_before(prog, i)
    if r is None:
        return None
    if prog.float_constants.get(r[1]) != (float32, 0.0):
        return None
    return r[0]


def _reduce_epilogue_for(prog, i):
    """Index of an elementwise statement that only post-processes the output of the row reduction i (mean: x / n)."""
    st = prog.stmts[i]
    arr = st.out.array
    if arr.is_arg or arr.pinned or any(arr is src for src, _ in prog.copies):
        return None
    users = [(j, k) for j, o in enumerate(prog.stmts) for k, opd in enumerate(o.ins) if opd.array is arr]
    if len(users) != 1 or users[0][0] <= i:
        return None
    j, k = users[0]
    E = prog.stmts[j]
    shape = list(arr.shape)
    if not plain_operands(E):
        return None
    if (getattr(E, "softmax", False) or E.ndim != len(shape) or E.bounds != shape or E.out_read
            or any(it != "parallel" for it in E.iters) or E.out.array is None or E.out.array is arr
            or E.out.dims != list(range(E.ndim)) or E.ins[k].dims != list(range(E.ndim))
            or E.out.array.pinned or any(o.array is not None and o.array is not arr for o in E.ins)):
        return None
    for t in range(i + 1, j):
        o = prog.stmts[t]
        if o.out.array is E.out.array or E.out.array in [x.array for x in o.ins]:
            return None
    return j


def _rownorm_for(prog, i, epi_j):
    """Index of the elementwise statement S that finishes a row normalization of the row reduction i: the reduced value (after the
    epilogue statement epi_j, if any: mean, + eps, rsqrt) is read by exactly one statement S over the whole [rows..., k] space, which
    also reads the rows and writes a full row (rmsnorm: x * rsqrt(mean(x * x) + eps) * w; layernorm, l2 norm, ...). The reduction, the
    epilogue and S then run as one kernel (reduction.poly.compile_reduction(norm=S)). None when the pattern does not hold."""
    R = prog.stmts[i]
    n = R.ndim
    if n < 2:
        return None
    E = prog.stmts[epi_j] if epi_j is not None else None
    red = E.out.array if E is not None else R.out.array
    if red is None or red.is_arg or red.pinned or any(red is src for src, _ in prog.copies):
        return None
    users = [(j, k) for j, o in enumerate(prog.stmts) for k, opd in enumerate(o.ins) if opd.array is red]
    if len(users) != 1 or users[0][0] <= max(i, epi_j if epi_j is not None else i):
        return None
    if any(o.out.array is red for t, o in enumerate(prog.stmts) if t != (epi_j if E is not None else i)):
        return None
    j, k = users[0]
    S = prog.stmts[j]
    if (getattr(S, "softmax", False) or S.ndim != n or S.bounds != R.bounds or any(it != "parallel" for it in S.iters)
            or S.out_read or S.out.array is None or S.out.array.pinned or S.out.dims != list(range(n))):
        return None
    rd = S.ins[k]
    if [d for d in rd.dims if isinstance(d, int)] != list(range(n - 1)) or any(rd.off or []):    # one value per row
        return None
    for o in S.ins:                                       # every other operand: a scalar, a row constant or a full row
        if o.array is None or o.array is red:
            continue
        if (n - 1) in o.dims and (o.dims[-1] != n - 1 or o.dims.count(n - 1) != 1):
            return None
    ins = {id(o.array) for o in S.ins if o.array is not None}
    for t in range(i + 1, j):                              # S moves up to the reduction: nothing in between may conflict
        if t == epi_j:
            continue
        o = prog.stmts[t]
        if id(o.out.array) in ins or o.out.array is S.out.array or any(x.array is S.out.array for x in o.ins):
            return None
    return j


@dataclass(frozen=True)
class FusionGroup:
    """Candidate statement indices in prog.stmts. init holds a reduction's scalar SSA value."""

    main: int
    fill: int | None = None
    init: str | None = None
    epilogue: int | None = None
    norm: int | None = None

    @property
    def zero_init(self):
        return self.fill is not None and self.init is None


def match_group(prog, i):
    """Collect eligible producers and consumers without changing the statement list."""
    st = prog.stmts[i]
    enabled = os.getenv("AIC_EPILOGUE", "1") == "1"
    fill = _zero_fill_before(prog, i)
    if fill is not None:
        match = match_contraction(st) if enabled else None
        epi = matmul_epilogue_for(prog, i, match) if match else None
        return FusionGroup(i, fill=fill, epilogue=epi)

    if os.getenv("AIC_REDUCE", "1") != "1":
        return FusionGroup(i)
    if match_colreduce(st):
        source = fill_before(prog, i)
        return FusionGroup(i, *source) if source is not None else FusionGroup(i)
    if not match_rowreduce(st):
        return FusionGroup(i)
    source = fill_before(prog, i)
    if source is None:
        return FusionGroup(i)
    fill, init = source
    epi = _reduce_epilogue_for(prog, i) if enabled else None
    reduced = prog.stmts[epi] if epi is not None else st
    norm = None
    if enabled and os.getenv("AIC_ROWNORM", "1") == "1" and getattr(reduced, "tag", None) is None:
        norm = _rownorm_for(prog, i, epi)
    return FusionGroup(i, fill, init, epi, norm)
