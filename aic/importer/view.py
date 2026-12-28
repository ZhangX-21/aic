"""Layout ops: t, permute, transpose (a linalg.transpose copy, any element type), slice / split (tensor.extract_slice views over the base
array) and the shape-preserving aliases view / detach / alias / reshape (no code)."""

from itertools import accumulate

import torch

from aic.core.dialects import linalg, tensor

from .common import UnsupportedOp, fx_arg, tensor_type
from .registry import lower


def permute(em, operand, axes, *, attrs=None):
    a, shape = operand
    out = [shape[d] for d in axes]
    dt = em.dtype_of(a)
    dest = em.empty(out, dt), tensor_type(out, dt)
    result = linalg.transpose(em, (a, tensor_type(shape, dt)), dest, axes, attrs)
    em.dt[result] = dt
    return result, out


@lower(torch.ops.aten.t.default, op_kind="transpose", family="transform")
def _t(em, node, args):
    if len(node.args) != 1 or node.kwargs or len(args[0][1]) != 2:
        raise UnsupportedOp("aten.t on non-2D")
    return permute(em, args[0], [1, 0])


@lower(torch.ops.aten.permute.default)
def _permute(em, node, args):
    rank = len(args[0][1])
    dims = fx_arg(node, 1, "dims")
    if (not isinstance(dims, (list, tuple)) or len(dims) != rank
            or any(type(d) is not int or not -rank <= d < rank for d in dims)
            or len({d % rank for d in dims}) != rank):
        raise UnsupportedOp("invalid permutation")
    return permute(em, args[0], [d % rank for d in dims])


@lower(torch.ops.aten.transpose.int, op_kind="transpose", family="transform")
def _transpose(em, node, args, *, attrs=None):
    return transpose(em, args[0], fx_arg(node, 1, "dim0"), fx_arg(node, 2, "dim1"), attrs=attrs)


def transpose(em, operand, i, j, *, attrs=None):
    rank = len(operand[1])
    if any(type(axis) is not int or not -rank <= axis < rank for axis in (i, j)):
        raise UnsupportedOp("invalid transpose axes")
    axes = list(range(rank))
    axes[i], axes[j] = axes[j], axes[i]
    return permute(em, operand, axes, attrs=attrs)


def _groups(big, small):
    """Reassociation that merges consecutive dims of `big` into the dims of `small` (same element count), or None when some dim of
    `small` is not a product of consecutive dims of `big`. Unit dims join the group before them (trailing ones the last group)."""
    groups, i = [], 0
    for d in small:
        if i >= len(big):
            return None
        g, p = [i], big[i]
        i += 1
        while p < d and i < len(big):
            g.append(i)
            p *= big[i]
            i += 1
        if p != d:
            return None
        groups.append(g)
    if any(d != 1 for d in big[i:]):
        return None
    groups[-1].extend(range(i, len(big)))
    return groups


def _collapse(em, a, sa, out, dt):
    g = _groups(sa, out)
    if g is None:
        return None
    r = tensor.reshape(em, (a, tensor_type(sa, dt)), g, tensor_type(out, dt))
    em.dt[r] = dt or torch.float32
    return r


def _expand(em, a, sa, out, dt):
    g = _groups(out, sa)
    if g is None:
        return None
    r = tensor.reshape(em, (a, tensor_type(sa, dt)), g, tensor_type(out, dt), output_shape=out)
    em.dt[r] = dt or torch.float32
    return r


def _reshape(em, a, sa, out):
    """The same row-major buffer under another shape (tensor.collapse_shape / expand_shape; through one flat dim when the two shapes
    do not nest). No statement: the polyhedral stage maps the result to the buffer of its source (poly.Array.alias_of)."""
    if not em.gpu:
        raise UnsupportedOp("reshape on the cpu target")
    if not sa or not out or 0 in sa or 0 in out:
        raise UnsupportedOp(f"reshape {list(sa)} -> {list(out)}")
    dt = em.dtype_of(a)
    r = None
    if len(out) < len(sa):
        r = _collapse(em, a, sa, out, dt)
    elif len(out) > len(sa):
        r = _expand(em, a, sa, out, dt)
    if r is None:
        n = 1
        for d in sa:
            n *= d
        flat = a if len(sa) == 1 else _collapse(em, a, sa, [n], dt)
        r = flat if len(out) == 1 else _expand(em, flat, [n], out, dt)
    return r, list(out)


@lower(torch.ops.aten.view.default,
       torch.ops.aten.detach.default,
       torch.ops.aten.alias.default,
       torch.ops.aten._unsafe_view.default,
       torch.ops.aten.reshape.default,
       torch.ops.aten.squeeze.dim,
       torch.ops.aten.squeeze.dims)
def alias_view(em, node, args):
    """view / reshape / detach / alias / squeeze / unsqueeze: a shape-preserving one is the same value (no code); one that changes the
    shape is a reshape view (_reshape)."""
    return alias_result(em, args[0], node.meta.get("val"))


def alias_result(em, operand, meta):
    a, sa = operand
    if not isinstance(meta, torch.Tensor) or meta.dtype is not em.dtype_of(a):
        raise UnsupportedOp("view without a same-dtype result")
    out = list(meta.shape)
    if out == list(sa):
        return a, list(sa)
    return _reshape(em, a, sa, out)


def slice_view(em, a, sa, dim, start, end):
    """tensor.extract_slice of dim `dim` (a view: statement_lowering.resolve_views makes statements read the base at an offset)."""
    dt = em.dtype_of(a)
    out = list(sa)
    out[dim] = end - start
    if 0 in out:
        raise UnsupportedOp("empty slice requires the original FX view")
    offsets = [start if i == dim else 0 for i in range(len(sa))]
    r = tensor.extract_slice(em, (a, tensor_type(sa, dt)), offsets, out, tensor_type(out, dt))
    em.dt[r] = dt
    return r, out


@lower(torch.ops.aten.slice.Tensor, op_kind="slice", family="transform")
def _slice(em, node, args):
    return slice_tensor(em, args[0], fx_arg(node, 1, "dim", 0), fx_arg(node, 2, "start"),
                        fx_arg(node, 3, "end"), fx_arg(node, 4, "step", 1))


def slice_tensor(em, operand, dim=0, start=None, end=None, step=1):
    a, sa = operand
    if (type(step) is not int or step != 1 or type(dim) is not int or not -len(sa) <= dim < len(sa)
            or any(v is not None and type(v) is not int for v in (start, end))):
        raise UnsupportedOp("unsupported slice axis or step")
    dim %= len(sa)
    start, end, _ = slice(start, end, step).indices(sa[dim])
    end = max(start, end)
    return slice_view(em, a, sa, dim, start, end)


def _split_sizes(node, extent):
    if node.target is torch.ops.aten.split_with_sizes.default:
        sizes = fx_arg(node, 1, "split_sizes")
        if (not isinstance(sizes, (list, tuple)) or any(type(v) is not int or v < 0 for v in sizes)
                or sum(sizes) != extent):
            raise UnsupportedOp("invalid split sizes")
        return list(sizes)
    n = fx_arg(node, 1, "split_size")
    if type(n) is not int or n < 0 or (n == 0 and extent):
        raise UnsupportedOp("invalid split size")
    if extent == 0:
        return [0]
    return [min(n, extent - i) for i in range(0, extent, n)]


@lower(torch.ops.aten.split.Tensor, torch.ops.aten.split_with_sizes.default)
def _split(em, node, args):
    """x.split / x.chunk: remember the pieces; each `getitem` of the result becomes one slice view."""
    (a, sa) = args[0]
    dim = fx_arg(node, 2, "dim", 0)
    if type(dim) is not int or not -len(sa) <= dim < len(sa):
        raise UnsupportedOp("invalid split axis")
    dim %= len(sa)
    sizes = _split_sizes(node, sa[dim])
    starts = list(accumulate(sizes, initial=0))[:-1]
    return ("split", a, list(sa), dim, starts, sizes), None
