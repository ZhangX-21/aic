"""aic.importer.reinplace on hand-built FX graphs: the clones around an in-place op go away only when no node reads the old value of the
buffer afterwards. Every case runs the graph before and after the pass on copies of the same inputs; the results and the final buffer
contents must be identical (a wrong rewrite shows up as dirty data), and the expected clone decision is asserted.
Run: python tests/test_reinplace.py"""

import operator

import torch

from aic.importer.reinplace import reinplace

AF2 = torch.ops.higher_order.auto_functionalized_v2
A = torch.ops.aten


@torch.library.custom_op("aictest2::store", mutates_args=["cache"])
def store(cache: torch.Tensor, x: torch.Tensor, i: int) -> None:
    cache[i].copy_(x)


def build(spec):
    """spec(g, cache, x, hop) -> outputs; hop(base, row, src) adds auto_functionalized_v2(store) and returns (node, new_version)."""
    g = torch.fx.Graph()
    cache, x = g.placeholder("cache"), g.placeholder("x")
    hops = []

    def hop(base, row, src):
        n = g.call_function(AF2, (torch.ops.aictest2.store.default,),
                            {"x": src, "i": row, "_cache_base_index": 0, "_all_bases": [base]})
        hops.append(n)
        return n, g.call_function(operator.getitem, (n, 1))

    outs, copy_back = spec(g, cache, x, hop)
    if copy_back is not None:
        g.call_function(A.copy_.default, (cache, copy_back))
    g.output(tuple(outs))
    return torch.fx.GraphModule(torch.nn.Module(), g), hops


def run(gm, cache, x):
    c = cache.clone()
    out = gm(c, x.clone())
    return out, c


def case(name, spec, expect_inplace):
    gm, _ = build(spec)
    ref_out, ref_cache = run(gm, CACHE, X)
    before = str(gm.graph)
    gm2 = reinplace(gm)
    assert str(gm.graph) == before
    assert (gm2 is not gm) == any(expect_inplace)
    out, cache = run(gm2, CACHE, X)
    hops = [nd for nd in gm2.graph.nodes if nd.target is AF2]
    inplace = [nd.kwargs.get("_only_clone_these_bases") == () for nd in hops]
    ok = all(torch.equal(a, b) for a, b in zip(ref_out, out)) and torch.equal(ref_cache, cache) and inplace == expect_inplace
    print(("PASS " if ok else "FAIL ") + f"{name:46s} in place per op: {inplace}  (expected {expect_inplace})")
    return ok


CACHE = torch.arange(8 * 16, dtype=torch.float32).reshape(8, 16)
X = torch.full((16,), -1.0)


def plain(g, cache, x, hop):
    _, new = hop(cache, 1, x)
    return [g.call_function(A.mul.Tensor, (x, 2))], new


def read_before(g, cache, x, hop):
    s = g.call_function(A.sum.default, (cache,))
    _, new = hop(cache, 1, x)
    return [s], new


def read_old_after(g, cache, x, hop):               # a node after the write still reads the buffer: it expects the OLD data
    _, new = hop(cache, 1, x)
    s = g.call_function(A.sum.default, (cache,))
    return [s], new


def view_read_after(g, cache, x, hop):               # a view taken before the write, read after it
    v = g.call_function(A.slice.Tensor, (cache, 0, 0, 4))
    _, new = hop(cache, 1, x)
    s = g.call_function(A.sum.default, (v,))
    return [s], new


def alias_base_read_after(g, cache, x, hop):         # the written base is a detach() of the cache; the cache itself is read after
    d = g.call_function(A.detach.default, (cache,))
    _, new = hop(d, 1, x)
    s = g.call_function(A.sum.default, (cache,))
    return [s], None


def alias_base_clean(g, cache, x, hop):             # the new version goes back to the cache: the graph mutates its input
    d = g.call_function(A.detach.default, (cache,))
    _, new = hop(d, 1, x)
    return [g.call_function(A.mul.Tensor, (x, 2))], new


def input_not_written_back(g, cache, x, hop):        # the graph says the input is unchanged: an in place write would change it
    _, new = hop(cache, 1, x)
    return [g.call_function(A.sum.default, (new,))], None


def returns_old_base(g, cache, x, hop):              # the old buffer is a graph output
    _, new = hop(cache, 1, x)
    return [cache], new


def chain(g, cache, x, hop):
    _, v1 = hop(cache, 1, x)
    _, v2 = hop(v1, 2, x)
    return [g.call_function(A.mul.Tensor, (x, 2))], v2


def chain_old_version_read_after(g, cache, x, hop):  # version 1 is read after the second write
    _, v1 = hop(cache, 1, x)
    _, v2 = hop(v1, 2, x)
    s = g.call_function(A.sum.default, (v1,))
    return [s], v2


def intermediate(g, cache, x, hop):                  # the base is a fresh tensor, written and then read through its new version
    t = g.call_function(A.mul.Tensor, (cache, 1))
    _, new = hop(t, 3, x)
    return [g.call_function(A.sum.default, (new,))], None


def intermediate_old_read_after(g, cache, x, hop):
    t = g.call_function(A.mul.Tensor, (cache, 1))
    _, new = hop(t, 3, x)
    return [g.call_function(A.sum.default, (t,))], None


def intermediate_read_before_new_after(g, cache, x, hop):
    """The module_sinkhorn_start / module_moe / module_sinkhorn_join shape: a fresh buffer is read (by the op ordered after the start), then
    mutated (the join), then read again by the next layer. No clone: a clone before the join would copy the buffer before the stream wait."""
    t = g.call_function(A.mul.Tensor, (cache, 1))
    before = g.call_function(A.mul.Tensor, (t, 2))
    _, new = hop(t, 3, x)
    return [before, g.call_function(A.sum.default, (new,))], None


def test_reinplace_aliases():
    for name, spec, expect in (
        ("write + copy back", plain, [True]),
        ("old value read before the write", read_before, [True]),
        ("old value read after the write", read_old_after, [False]),
        ("view of the buffer read after the write", view_read_after, [False]),
        ("base is a detach, the cache is read after", alias_base_read_after, [False]),
        ("base is a detach, written back, nothing else reads", alias_base_clean, [True]),
        ("input written but not written back", input_not_written_back, [False]),
        ("old buffer returned", returns_old_base, [False]),
        ("two writes in a row", chain, [True, True]),
        ("two writes, version 1 read after the second", chain_old_version_read_after, [True, False]),
        ("fresh intermediate written, new version read", intermediate, [True]),
        ("fresh intermediate written, old read after", intermediate_old_read_after, [False]),
        ("fresh buffer read, mutated, read again (join)", intermediate_read_before_new_after, [True]),
    ):
        assert case(name, spec, expect)


if __name__ == "__main__":
    test_reinplace_aliases()
