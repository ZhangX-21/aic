"""Speculatively remove functionalization copies while preserving the original FX graph.

A write can reuse a buffer only if no later reader needs the old value.
Keep the caller's parameters, buffers and submodules live in the candidate.
"""

import operator
from copy import deepcopy

import torch

from aic.policy import disabled_rewrites

_AF2 = torch.ops.higher_order.auto_functionalized_v2
_TRITON_FN = torch.ops.higher_order.triton_kernel_wrapper_functional
_TRITON_MUT = torch.ops.higher_order.triton_kernel_wrapper_mutation
_COPY_ = torch.ops.aten.copy_.default


def _is_view(node):
    t = node.target
    if t is operator.getitem and isinstance(node.args[0], torch.fx.Node):       # one piece of a split / unbind: a view too
        return _is_view(node.args[0])
    if not isinstance(t, torch._ops.OpOverload):
        return False
    return any(r.alias_info is not None for r in t._schema.returns)


def _prev_version(node):
    """The buffer `node` is the functionalized new version of, else None: getitem(auto_functionalized_v2(op, _all_bases=[..]), n_ret + i)
    is the new version of base i, getitem(triton_kernel_wrapper_functional(..), name) that of the tensor `name`."""
    if not (isinstance(node, torch.fx.Node) and node.target is operator.getitem and isinstance(node.args[0], torch.fx.Node)):
        return None
    hop = node.args[0]
    if hop.target is _TRITON_FN:
        t = hop.kwargs["kwargs"].get(node.args[1]) if isinstance(node.args[1], str) and node.args[1] in hop.kwargs["tensors_to_clone"] else None
        return t if isinstance(t, torch.fx.Node) else None
    if hop.target is not _AF2:
        return None
    op = hop.args[0]
    if not isinstance(op, torch._ops.OpOverload) or not isinstance(node.args[1], int):
        return None
    k = node.args[1] - max(1, len(op._schema.returns))
    bases = hop.kwargs.get("_all_bases", [])
    return bases[k] if 0 <= k < len(bases) else None


_SAME_DATA_OPS = (torch.ops.aten.detach.default, torch.ops.aten.alias.default,
                  torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default)


def _same_data_parent(node):
    """`node` is a view that shows all the bytes of its argument in the same order (detach / alias / a shape view without dtype conversion)."""
    if not (isinstance(node, torch.fx.Node) and node.op == "call_function" and node.target in _SAME_DATA_OPS and node.args
            and isinstance(node.args[0], torch.fx.Node)):
        return None
    a, b = node.meta.get("val"), node.args[0].meta.get("val")
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or a.numel() * a.element_size() != b.numel() * b.element_size():
        return None
    return node.args[0]


def _walk(node):
    """(buffer, in_place) of a value: the buffer it is a version or a same-data view of, following functionalized writes backwards;
    in_place is False when some write on the way still clones its buffer (so the value lives in a copy)."""
    in_place = True
    while True:
        p = _prev_version(node)
        if p is not None:
            hop = node.args[0]
            clone = hop.kwargs.get("_only_clone_these_bases") if hop.target is _AF2 else None
            if hop.target is not _AF2 or clone is None or node.args[1] - max(1, len(hop.args[0]._schema.returns)) in clone:
                in_place = False
            node = p
            continue
        q = _same_data_parent(node)
        if q is None:
            return node, in_place
        node = q


def _storage_root(node):
    while (isinstance(node, torch.fx.Node) and node.op == "call_function" and _is_view(node) and node.args
           and isinstance(node.args[0], torch.fx.Node)):
        node = node.args[0]
    return node


def _holders(base):
    """Every node that holds the data of the buffer behind `base` as it was at or before `base`: `base`, its older versions along the
    functionalized chain, the storage roots of those (a detach / view / slice of a cache is only a name for the same bytes) and every view
    of any of them. Writing the buffer in place changes what all of these read."""
    seen, todo = set(), [base]
    while todo:
        n = todo.pop()
        if n in seen or not isinstance(n, torch.fx.Node):
            continue
        seen.add(n)
        todo.append(_storage_root(n))
        p = _prev_version(n)
        if p is not None:
            todo.append(p)
        todo.extend(u for u in n.users if _is_view(u))
    return seen


def _is_copy_back(u, holders):
    """`copy_(buffer, newer_version_of_the_same_buffer)`: the epilogue that writes the functionalized result back."""
    if u.target is not _COPY_ or len(u.args) < 2 or u.args[0] not in holders:
        return False
    # A sibling slice or dtype view in holders need not denote the same values.
    source = _prev_version(u.args[1])
    if source is None:
        return False
    while (previous := _prev_version(source)) is not None:
        source = previous
    while isinstance(source, torch.fx.Node) and source.target in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
        source = source.args[0]
    return source is u.args[0] and source is not u.args[1]


def _must_clone(base, hop, order):
    """True if writing the buffer behind `base` in place could leave dirty data, so it has to stay cloned:
    - a node placed after `hop` reads the buffer through a name that, before functionalization, meant the data before the write; or
    - the buffer is a graph input and the graph does not write the new version back to it (the program says the input is unchanged)."""
    holders = _holders(base)
    if any(h.op in ("placeholder", "get_attr") for h in holders) and not any(
            _is_copy_back(u, holders) for h in holders for u in h.users):
        return True
    for h in holders:
        for u in h.users:
            if u is hop or order[u] <= order[hop] or _is_copy_back(u, holders):
                continue
            return True
    return False


def _chain_inplace(src):
    """True if every write between `src` and the buffer it updates is in place (no clone)."""
    return _walk(src)[1]


def _reinplace_af2(gm, order):
    n, copy_backs = 0, []
    for hop in [x for x in gm.graph.nodes if x.op == "call_function" and x.target is _AF2]:
        bases = hop.kwargs.get("_all_bases", [])
        if (hop.kwargs.get("_only_clone_these_bases") is not None or not all(isinstance(b, torch.fx.Node) for b in bases)
                or not isinstance(hop.args[0], torch._ops.OpOverload)):
            continue
        keep = tuple(i for i, b in enumerate(bases) if _must_clone(b, hop, order))
        if len(keep) == len(bases):
            continue
        hop.kwargs = {**hop.kwargs, "_only_clone_these_bases": keep}
        n += len(bases) - len(keep)
        for i, b in enumerate(bases):
            if i not in keep:
                copy_backs += [u for h in _holders(b) for u in h.users if _is_copy_back(u, _holders(b))]
    for c in dict.fromkeys(copy_backs):               # copy_ of a buffer onto itself: only when every write on the way is in place
        if not c.users and _chain_inplace(c.args[1]):
            gm.graph.erase_node(c)
    return n


def _reinplace_triton(gm, order):
    n = 0
    for hop in [x for x in gm.graph.nodes if x.op == "call_function" and x.target is _TRITON_FN]:
        kw = hop.kwargs
        outs = {}
        for u in hop.users:
            if u.target is not operator.getitem or not isinstance(u.args[1], str):
                outs = None
                break
            outs[u] = u.args[1]
        if outs is None:
            continue
        args = kw["kwargs"]
        if any(not isinstance(args[k], torch.fx.Node) or _must_clone(args[k], hop, order) for k in kw["tensors_to_clone"]):
            continue
        mut_kw = {k: kw[k] for k in ("kernel_idx", "constant_args_idx", "grid", "tma_descriptor_metadata", "kwargs")}
        if kw.get("launch_kwargs"):
            mut_kw["launch_kwargs"] = kw["launch_kwargs"]
        with gm.graph.inserting_before(hop):
            gm.graph.call_function(_TRITON_MUT, (), mut_kw)
        for u, name in outs.items():
            u.replace_all_uses_with(args[name])
            gm.graph.erase_node(u)
        gm.graph.erase_node(hop)
        n += 1
    return n


def reinplace(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """Return the original graph on a miss. Only a successful compilation may use the copy."""
    if "reinplace" in disabled_rewrites():
        return gm
    if not any(node.op == "call_function" and node.target in (_AF2, _TRITON_FN, _COPY_)
               for node in gm.graph.nodes):
        return gm

    original = gm
    gm = torch.fx.GraphModule(original, deepcopy(original.graph))
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    n = _reinplace_af2(gm, order)
    order = {x: i for i, x in enumerate(gm.graph.nodes)}
    n += _reinplace_triton(gm, order)
    for c in [x for x in gm.graph.nodes if x.target is _COPY_ and not x.users and len(x.args) >= 2]:
        (dst, d_in), (src, s_in) = _walk(c.args[0]), _walk(c.args[1])
        # A dtype view shares bytes, but copy_ converts its numeric values.
        a, b = (arg.meta.get("val") for arg in c.args[:2])
        if (dst is src and d_in and s_in and isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
                and a.storage_offset() == b.storage_offset()):
            gm.graph.erase_node(c)                    # the new version is a view of the buffer it is copied into
            n += 1
    if not n:
        return original
    gm.graph.lint()
    gm.recompile()
    return gm
