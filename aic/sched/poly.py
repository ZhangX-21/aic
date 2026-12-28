"""ISL domains, dependences, scheduling and tiling for shared Linalg statements."""

import islpy as isl

from aic.core.errors import PolyUnsupported


def _dom(st):
    dims = ", ".join(f"d{i}" for i in range(st.ndim))
    cons = " and ".join(f"0 <= d{i} < {b}" for i, b in enumerate(st.bounds)) or "true"
    return isl.Set(f"{{ {st.name}[{dims}] : {cons} }}")


def _acc(st, opd):
    dims = ", ".join(f"d{i}" for i in range(st.ndim))
    idx = ", ".join((f"d{d} + {opd.offset(p)}" if isinstance(d, int) else str(d[1] + opd.offset(p)))
                    for p, d in enumerate(opd.dims))
    return isl.Map(f"{{ {st.name}[{dims}] -> {opd.array.name}[{idx}] }}").intersect_domain(_dom(st))


def _relations(stmts):
    """Domain, reads, writes and original-order schedule for a list of statements."""
    if any(st.captures for st in stmts):
        raise PolyUnsupported("non-affine tensor.extract requires a dedicated schedule")
    domain = isl.UnionSet("{ }")
    reads = isl.UnionMap("{ }")
    writes = isl.UnionMap("{ }")
    sched0 = isl.UnionMap("{ }")
    maxd = max((s.ndim for s in stmts), default=0)
    for k, st in enumerate(stmts):
        d = _dom(st)
        domain = domain.union(isl.UnionSet.from_set(d))
        for opd in st.ins:
            if opd.array is not None:
                reads = reads.union(isl.UnionMap.from_map(_acc(st, opd)))
        if st.out_read:
            reads = reads.union(isl.UnionMap.from_map(_acc(st, st.out)))
        writes = writes.union(isl.UnionMap.from_map(_acc(st, st.out)))
        dims = ", ".join(f"d{i}" for i in range(st.ndim))
        pad = ", ".join(["0"] * (maxd - st.ndim))
        tgt = ", ".join([str(k)] + [f"d{i}" for i in range(st.ndim)] + ([pad] if pad else []))
        m = isl.Map(f"{{ {st.name}[{dims}] -> [{tgt}] }}").intersect_domain(d)
        sched0 = sched0.union(isl.UnionMap.from_map(m))
    return domain, reads, writes, sched0


def compute_deps(stmts):
    """Returns (validity, raw) dependence union maps in original execution order."""
    domain, reads, writes, sched0 = _relations(stmts)
    before = sched0.lex_lt_union_map(sched0)
    raw = writes.apply_range(reads.reverse()).intersect(before)
    war = reads.apply_range(writes.reverse()).intersect(before)
    waw = writes.apply_range(writes.reverse()).intersect(before)
    return domain, raw.union(war).union(waw), raw


def build_schedule(prog, tile=32):
    domain, validity, raw = compute_deps(prog.stmts)
    sc = isl.ScheduleConstraints.on_domain(domain)
    sc = sc.set_validity(validity).set_coincidence(validity).set_proximity(raw)
    sched = sc.compute_schedule()
    if tile:
        sched = _tile(sched, tile)
    return sched


def _tile(sched, size):
    def visit(node):
        if (node.get_type() == isl.schedule_node_type.band and node.band_get_permutable()
                and node.band_n_member() >= 2):
            space = node.band_get_space()
            sizes = isl.MultiVal.zero(space)
            for i in range(node.band_n_member()):
                sizes = sizes.set_val(i, isl.Val.int_from_si(node.get_ctx(), size))
            node = node.band_tile(sizes)
        return node

    root = sched.get_root()
    root = root.map_descendant_bottom_up(visit)
    return root.get_schedule()


def check_parallel(st, dims):
    _, validity, _ = compute_deps([st])
    deps = isl.Map.from_union_map(validity) if not validity.is_empty() else None
    if deps is None:
        return
    names = ", ".join(f"d{i}" for i in range(st.ndim))
    names2 = ", ".join(f"e{i}" for i in range(st.ndim))
    for m in dims:
        eq = isl.Map(f"{{ {st.name}[{names}] -> {st.name}[{names2}] : d{m} = e{m} }}")
        if not deps.is_subset(eq):
            raise PolyUnsupported(f"dim d{m} of {st.name} carries a dependence")
