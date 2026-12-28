"""Identify supported row and column reductions and their combining operations."""

from aic.problems.reduction import ReductionOp

_COMBINERS = {"arith.addf": ReductionOp.SUM, "arith.maximumf": ReductionOp.MAXIMUM}


def match_rowreduce(st):
    """The combiner if st is  out[rows..] (op)= f(ins[rows.., k])  with k the innermost iteration dim."""
    n = st.ndim
    if st.iters != ["parallel"] * (n - 1) + ["reduction"] or not st.out_read or st.out.array is None:
        return None
    cons = [b for b in st.body if st.out_arg in b[2]]
    if len(cons) != 1 or cons[0][0] != st.yield_name or cons[0][1] not in _COMBINERS:
        return None
    for d in st.out.dims:
        if d == n - 1:
            return None
    for opd in st.ins:
        if opd.array is None:
            continue
        if (n - 1) in opd.dims and (opd.dims[-1] != n - 1 or opd.dims.count(n - 1) != 1):
            return None
    return _COMBINERS[cons[0][1]]


def match_colreduce(st):
    """The combiner op if st reduces dim n-2 and the contiguous last dim n-1 is parallel: out[.., c] (op)= f(ins[.., r, c])."""
    n = st.ndim
    if n < 2 or st.iters[n - 2] != "reduction" or any(it != "parallel" for k, it in enumerate(st.iters) if k != n - 2):
        return None
    if not st.out_read or st.out.array is None:
        return None
    cons = [b for b in st.body if st.out_arg in b[2]]
    if len(cons) != 1 or cons[0][0] != st.yield_name or cons[0][1] not in _COMBINERS:
        return None
    if (n - 2) in st.out.dims or (n - 1) not in st.out.dims or st.out.dims[-1] != n - 1:
        return None
    for opd in st.ins:
        if opd.array is not None and (n - 1) in opd.dims and (opd.dims[-1] != n - 1 or opd.dims.count(n - 1) != 1):
            return None
    return _COMBINERS[cons[0][1]]
