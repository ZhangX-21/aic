"""Paged MQA logits with byte-addressed keys, scales and preserved output padding."""
import torch

from aic.core.dialects import arith as a, bufferization, compute, linalg, math, tensor
from aic.core.dialects.affine_map import affine_map, dim
from aic.core.dialects.arith import ICmp
from aic.core.dtypes import float32, float8_e4m3fn, index, int32
from ..common import ImporterEmitter, memref_type, tensor_type


class PagedCall:
    def __init__(self, tensors):
        self.em = ImporterEmitter()
        self.args = []
        self.inputs = []
        for i, x in enumerate(tensors):
            strides = None if x.is_contiguous() else x.stride()
            arg = (f"%in{i}", memref_type(x.shape, x.dtype, strides))
            self.args.append(arg)
            self.inputs.append((self.em.input_tensor(arg, x.shape, x.dtype), tensor_type(x.shape, x.dtype)))
        self.start = len(self.em.lines)
        self.zero = a.const(self.em, 0.0)

    def stage(self, axes, shape, inputs, body, *, dtype=torch.float32, reduce="", init=None):
        """Name the parallel axes first, followed by the reduced axes."""
        loops = axes + reduce
        ty = tensor_type(shape, dtype)
        output = self.em.empty(shape, dtype), ty
        if reduce:
            output = linalg.fill(self.em, self.zero if init is None else init, output), ty
        maps = [affine_map(len(loops), [dim(loops.index(c)) for c in names])
                for names in [*(name for name, _ in inputs), axes]]
        iters = linalg.iterator_types(len(loops), range(len(axes), len(loops)))
        result = linalg.generic(self.em, [x for _, x in inputs], [output], maps, iters, body)
        return result, ty

    def finish(self, role, outputs, regions):
        if regions:
            lines = self.em.lines[self.start:]
            del self.em.lines[self.start:]
            values = compute.compute(self.em, "mla_" + role, role, lines, [v for v, _, _ in outputs])
        else:
            values = [v for (v, _), _, _ in outputs]
        for i, (value, ((_, ty), shape, dtype)) in enumerate(zip(values, outputs, strict=True)):
            self.args.append((f"%out{i}", memref_type(shape, dtype)))
            bufferization.materialize_in_destination(self.em, (value, ty), self.args[-1])
        return self.em.module(role, self.args)


def _accumulate(b, x, y, acc):
    return a.addf(b, acc, a.mulf(b, x, y))


def _coord(b, axis):
    return a.cast(b, linalg.index(b, axis), int32)


def _read(b, source, *coords):
    return tensor.extract(b, source, [a.cast(b, x, index) for x in coords])


def _scale(b, byte, offset):
    """Decode a little-endian FP32 scale from byte storage."""
    bits = a.cast(b, byte(offset), int32)
    for i in range(1, 4):
        chunk = a.cast(b, byte(a.addi(b, offset, i)), int32)
        bits = a.ori(b, bits, a.shli(b, chunk, 8 * i))
    return a.bitcast(b, bits, int32, float32)


def _fp8(b, x):
    return a.extf(b, a.bitcast(b, x, x.ty, float8_e4m3fn), float8_e4m3fn, float32)


def _pmqa(c, shape):
    q, kv, weights, lengths, pages, previous = c.inputs

    def address(b, length):
        row, col = _coord(b, 0), _coord(b, 1)
        live = a.cmpi(b, ICmp.SLT, col, length)
        page = _read(b, pages, row, a.divui(b, col, 64))
        pg = a.select(b, live, page, a.const(b, 0, int32), int32)

        def byte(offset):
            return _read(b, kv, pg, a.divui(b, offset, 132), a.const(b, 0, int32), a.remui(b, offset, 132))

        return byte, a.remui(b, col, 64), live

    def key(b, length, _):
        byte, lane, _ = address(b, length)
        return _fp8(b, byte(a.addi(b, a.muli(b, lane, 128), _coord(b, 2))))

    keys = c.stage("bkd", (*shape, 128), [("b", lengths)], key)
    query = c.stage("bhd", (shape[0], 64, 128), [],
                    lambda b, _: a.extf(b, tensor.extract(b, q, [linalg.index(b, 0), a.const(b, 0, index),
                                                                linalg.index(b, 1), linalg.index(b, 2)]),
                                        float8_e4m3fn, float32))
    scores = c.stage("bkh", (*shape, 64), [("bhd", query), ("bkd", keys)], _accumulate, reduce="d")

    def weighted(b, score, w, acc):
        return _accumulate(b, a.addf(b, score, math.absf(b, score)), w, acc)

    total = c.stage("bk", shape, [("bkh", scores), ("bh", weights)], weighted, reduce="h")

    def rescale(b, x, length, old, _):
        byte, lane, live = address(b, length)
        scale = _scale(b, byte, a.addi(b, a.muli(b, lane, 4), 8192))
        result = a.mulf(b, a.mulf(b, x, a.const(b, 0.5)), scale)
        return a.select(b, live, result, old)

    out = c.stage("bk", shape, [("bk", total), ("b", lengths), ("bk", previous)], rescale)
    return [(out, shape, torch.float32)]


def import_pmqa(tensors, *, regions):
    pages, out = tensors[-2:]
    if (len(out.shape) != 2 or len(pages.shape) != 2 or pages.shape[0] != out.shape[0]
            or pages.shape[1] * 64 < out.shape[1]):
        raise ValueError("page table must cover the padded logits width")
    call = PagedCall(tensors)
    return call.finish("pmqa", _pmqa(call, tensors[-1].shape), regions)
