"""Logical HCA core on one rank, including the collective boundary and state.

The receive operand represents the four published rank slices. The local
slice is replaced by this rank's send. Lowering binds the exchange to the
ping-pong push plane, and aliases updated state to the incoming buffers.
"""
import torch

from aic.core.dialects import arith as a, bufferization, linalg, tensor
from aic.core.dialects.affine_map import identity_map
from aic.core.dtypes import bfloat16, index, int1, int16, int32
from aic.problems.hca.postmix import HcaPostmixProblem
from ..common import Rows, memref_type
from ..attention import merge_partials
from .partial import _attention, _cache, _publish, _query
from .postmix import _mix, _pack, _quantize


def _exchange(em, local, peers, rank):
    # The receiver polls 64-bit atoms. An all-zero atom travels as
    # [-0, +0, +0, +0] so it cannot be mistaken for an empty slot.
    def gather(b, _):
        t, h, k = [linalg.index(b, i) for i in range(3)]
        r, head = a.divui(b, h, 16), a.remui(b, h, 16)
        col = a.remui(b, k, 4)
        begin = a.subi(b, k, col)
        bits = a.const(b, 0, int16)
        for j in range(4):
            v = tensor.extract(b, em.typed(local), [t, head, a.addi(b, begin, j)])
            bits = a.ori(b, bits, a.bitcast(b, v, bfloat16, int16))
        marker = a.andi(b, a.cmpi(b, a.ICmp.EQ, col, 0), a.cmpi(b, a.ICmp.EQ, bits, 0))
        value = tensor.extract(b, em.typed(local), [t, head, k])
        minus_zero = a.bitcast(b, a.const(b, -32768, int16), int16, bfloat16)
        sent = a.select(b, marker, minus_zero, value, bfloat16)
        peer = tensor.extract(b, em.typed(peers), [t, r, head, k])
        return a.select(b, a.cmpi(b, a.ICmp.EQ, r, rank), sent, peer, bfloat16)

    return em.map([6, 64, 512], gather, torch.bfloat16)


def _advance(em, sync, epoch, counter, late):
    def step(b, old, _):
        i = linalg.index(b, 0)
        # One sequence increment per grid, with carry across the two words.
        lo = tensor.extract(b, em.typed(sync), [a.const(b, 2, index)])
        value = a.addi(b, lo, 1 << 20)
        carry = a.extui(b, a.cmpi(b, a.ICmp.ULT, value, lo), int1, int32)
        high = a.select(b, a.cmpi(b, a.ICmp.EQ, i, 3), a.addi(b, old, carry), old, int32)
        return a.select(b, a.cmpi(b, a.ICmp.EQ, i, 2), value, high, int32)

    flags = em.map([14], step, torch.int32, [sync], [identity_map(1)])
    tickets = counter[1][0] * (2 if late else 1)
    grid = em.map([1], lambda b, v, _: a.addi(b, v, tickets), torch.int64, [epoch], [identity_map(1)])
    phase = em.map(counter[1], lambda b, v, _: a.xori(b, v, 1), torch.int32, [counter], [identity_map(1)])
    return flags, grid, phase


def import_core(p, frequencies, blocks, rank, *, late, regions):
    # Persistent V4 ABI uses 128 window IDs and 1024 extra IDs in 64-slot tiles.
    if p.tiles != 18:
        raise ValueError("unsupported persistent HCA geometry")
    em = Rows("hca_core", 6)
    caches = [em.operand([n, s], torch.uint8) for n, s in
              ((p.window_pages, p.window_stride), (p.extra_pages, p.extra_stride))]
    ids = [em.typed(em.operand([6, n], torch.int32)) for n in (128, 1024)]
    lengths = [em.typed(em.operand([6], torch.int32)) for _ in range(2)]
    q = em.operand([6, 16, 512], torch.bfloat16)
    freq = em.operand([frequencies, 64])
    pos = em.operand([6], torch.int64)
    sink = em.operand([16])
    peers = em.operand([6, 4, 16, 512], torch.bfloat16)
    sync = em.operand([14], torch.int32)
    epoch = em.operand([1], torch.int64)
    counter = em.operand([blocks], torch.int32)
    if late:
        mix = em.operand([64, 64], torch.bfloat16)
    start = len(em.lines)
    kv, valid = _cache(em, caches, ids, lengths, p)
    tiles = _attention(em, _query(em, q, em.typed(freq), em.typed(pos)), kv, valid, p)
    if late:
        first = _publish(em, 1, tiles, [], None, lengths[1], em.typed(pos))
        *tiles, sync = _publish(em, 2, tiles, first, em.typed(sync), lengths[1], em.typed(pos))
    out = _exchange(em, merge_partials(em, *tiles, sink), peers, rank)
    if late:
        mixed = _mix(em, out, mix, freq, pos)
        results = _pack(em, HcaPostmixProblem(6, 8, True), *_quantize(em, mixed))
    else:
        results = tiles
    outputs = (out, *results, *_advance(em, sync, epoch, counter, late))
    if regions:
        outputs = em.region(start, "_result", *outputs)
    for pair in outputs:
        dst = em.fresh("out"), memref_type(pair[1], em.dtype_of(pair[0]))
        em.args.append(dst)
        bufferization.materialize_in_destination(em, em.typed(pair), dst)
    return em.module(em.kind, em.args)
