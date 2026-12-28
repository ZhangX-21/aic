"""Functional tensor semantics for individual MLA cache and metadata calls.

Indirect accesses are guarded SCF inside the tensor computation. Cache is an
in/out operand. As in EB, nonzero slot IDs must be distinct and in bounds.
"""
from mlir import ir
from mlir.dialects import arith as a, func, linalg, math, scf, tensor
from mlir.dialects.arith import CmpIPredicate as P

from aic.core.dialects import compute


def integer(bits):
    return ir.IntegerType.get_signless(bits)


def idx(n):
    return a.constant(ir.IndexType.get(), n)


def i32(n):
    return a.constant(integer(32), n)


def fp(n):
    return a.constant(ir.F32Type.get(), float(n))


def at(x, *indices):
    return tensor.extract(x, indices)


def choose(cond, ty, yes, no):
    branch = scf.IfOp(cond, [ty], has_else=True)
    for block, value in ((branch.then_block, yes), (branch.else_block, no)):
        with ir.InsertionPoint(block):
            scf.YieldOp([value()])
    return branch.result


def fold(end, init, step):
    loop = scf.ForOp(idx(0), end, idx(1), [init])
    with ir.InsertionPoint(loop.body):
        scf.YieldOp([step(loop.induction_variable, loop.inner_iter_args[0])])
    return loop.result


def tabulate(shape, ty, formula):
    """A parallel output domain, with indirect operands captured by the body."""
    out = tensor.EmptyOp(shape, ty).result
    rank = len(shape)
    op = linalg.GenericOp([out.type], [], [out], [ir.AffineMap.get_identity(rank)],
                          [linalg.IteratorType.parallel] * rank)
    with ir.InsertionPoint(op.regions[0].blocks.append(ty)):
        linalg.yield_([formula(*(linalg.IndexOp(i).result for i in range(rank)))])
    return op.result


def reduce_last(source, combine):
    """FP32 reduction over the final axis of a dense logical tensor."""
    shape = ir.RankedTensorType(source.type).shape
    ty = ir.F32Type.get()
    rank = len(shape)
    zero = tabulate(shape[:-1], ty, lambda *coords: fp(0))
    projection = ir.AffineMap.get(rank, 0, [ir.AffineDimExpr.get(i) for i in range(rank - 1)])
    it = linalg.IteratorType
    op = linalg.GenericOp([zero.type], [source], [zero], [ir.AffineMap.get_identity(rank), projection],
                          [it.parallel] * (rank - 1) + [it.reduction])
    block = op.regions[0].blocks.append(ty, ty)
    with ir.InsertionPoint(block):
        linalg.yield_([combine(*block.arguments)])
    return op.result


def prepare(p, qkv, weight, cs, positions):
    f32, bf = ir.F32Type.get(), ir.BF16Type.get()

    def latent(t, j):
        return a.extf(f32, at(qkv, t, a.addi(idx(p.hidden), j)))

    values = tabulate([p.tokens, 512], f32, latent)
    sums = reduce_last(values, lambda x, acc: math.fma(x, x, acc))

    def inv(t):
        return math.rsqrt(math.fma(at(sums, t), fp(1 / 512), fp(p.eps)))

    norms = tabulate([p.tokens], f32, inv)

    def normalize(t, j):
        product = a.mulf(at(values, t, j), a.extf(f32, at(weight, j)))
        return a.truncf(bf, a.mulf(at(norms, t), product))

    key = rotate_suffix(p.tokens, qkv, cs, positions, p.hidden + 512)
    return tabulate([p.tokens, 512], bf, normalize), key


def rotate_suffix(tokens, source, cs, positions, offset, *, query=False):
    """GPT-J on either the latent key or every head of a full query."""
    f32, bf = ir.F32Type.get(), ir.BF16Type.get()

    def rotate(t, *indices):
        *head, j = indices
        pair = a.divui(j, idx(2))
        col = a.addi(idx(offset), a.muli(pair, idx(2)))
        x = a.extf(f32, at(source, t, *head, col))
        y = a.extf(f32, at(source, t, *head, a.addi(col, idx(1))))
        pos = a.index_cast(ir.IndexType.get(), at(positions, t))
        c, s = at(cs, pos, pair), at(cs, pos, a.addi(pair, idx(32)))
        real = math.fma(x, c, a.negf(a.mulf(y, s)))
        imag = math.fma(y, c, a.mulf(x, s))
        odd = a.cmpi(P.ne, a.remui(j, idx(2)), idx(0))
        return a.truncf(bf, a.select(odd, imag, real))

    return tabulate([tokens, 16, 64] if query else [tokens, 64], bf, rotate)


def pack(m, x, rope):
    f32, byte = ir.F32Type.get(), integer(8)

    def grouped(t, group, j):
        col = a.addi(a.muli(group, idx(128)), j)
        return a.extf(f32, at(x, t, col))

    values = tabulate([m, 4, 128], f32, grouped)
    peaks = reduce_last(values, lambda value, acc: a.maxnumf(acc, math.absf(value)))
    scales = tabulate([m, 4], f32, lambda t, g: a.divf(at(peaks, t, g), fp(448)))

    def get_byte(value, j, width):
        ty = integer(8 * width)
        shift = a.index_cast(ty, a.muli(a.remui(j, idx(width)), idx(8)))
        return a.trunci(byte, a.shrui(a.bitcast(ty, value), shift))

    def encode(t, j):
        def code():
            inv = a.divf(fp(1), at(scales, t, a.divui(j, idx(128))))
            value = a.mulf(inv, a.extf(f32, at(x, t, j)))
            mag = a.minnumf(math.absf(value), fp(448))
            clipped = math.copysign(mag, value)
            return a.bitcast(byte, a.truncf(ir.Float8E4M3FNType.get(), clipped))

        def suffix():
            group = a.divui(a.subi(j, idx(512)), idx(4))
            return get_byte(at(scales, t, group), j, 4)
        return choose(a.cmpi(P.ult, j, idx(512)), byte, code, suffix)

    def rotary(t, j):
        return get_byte(at(rope, t, a.divui(j, idx(2))), j, 2)

    return tabulate([m, 528], byte, encode), tabulate([m, 128], byte, rotary)


def scatter(m, nope, rope, cache, loc):
    def assemble(t, j):
        return choose(a.cmpi(P.ult, j, idx(528)), integer(8),
                      lambda: at(nope, t, j), lambda: at(rope, t, a.subi(j, idx(528))))

    packed = tabulate([m, 656], integer(8), assemble)

    def row(t, dst):
        slot = a.index_cast(ir.IndexType.get(), at(loc, t))

        def write(j, buf):
            return tensor.insert(at(packed, t, j), buf, [slot, j])

        return choose(a.cmpi(P.ne, slot, idx(0)), dst.type,
                      lambda: fold(idx(656), dst, write), lambda: dst)
    return fold(idx(m), cache, row)


def window(p, seq, table, rows, mapped, ragged):
    ty = integer(32)

    def length(t):
        return choose(a.cmpi(P.ult, t, idx(p.lengths)), ty,
                      lambda: a.maxsi(at(seq, t), i32(0)), lambda: i32(0))

    lens = tabulate([p.rows], ty, lambda t: a.minsi(length(t), i32(p.window)))

    def slots(t, j):
        count = at(lens, t)

        def lookup():
            src = at(rows, t) if mapped else a.index_cast(ty, t)
            pos = a.addi(a.subi(length(t), count), a.index_cast(ty, j))
            if ragged:
                return a.addi(src, pos)
            r = a.index_cast(ir.IndexType.get(), src)
            c = a.index_cast(ir.IndexType.get(), a.divui(pos, i32(p.page)))
            valid = a.andi(a.cmpi(P.ult, r, tensor.dim(table, idx(0))),
                           a.cmpi(P.ult, c, tensor.dim(table, idx(1))))
            return choose(valid, ty, lambda: a.addi(a.muli(at(table, r, c), i32(p.page)),
                                                    a.remui(pos, i32(p.page))), lambda: i32(-1))
        return choose(a.cmpi(P.ult, a.index_cast(ty, j), count), ty, lookup, lambda: i32(-1))

    def indexer(t):
        return a.maxsi(a.subi(at(seq, t), i32(p.window)), i32(0))
    return [tabulate([p.rows, p.window], ty, slots), lens, tabulate([p.lengths], ty, indexer)]


def expand(n, capacity, ext, seq):
    ty = integer(32)

    def prefix(t):
        return fold(t, i32(0), lambda j, acc: a.addi(acc, at(ext, j)))

    offsets = tabulate([n], ty, prefix)

    def row(t, dst):
        count = at(ext, t)
        base = a.subi(at(seq, t), count)

        def store(j, buf):
            col = a.index_cast(ty, j)
            offset = a.addi(at(offsets, t), col)
            value = a.maxsi(a.addi(a.addi(base, col), i32(1)), i32(0))
            return choose(a.cmpi(P.ult, offset, i32(capacity)), buf.type,
                          lambda: tensor.insert(value, buf, [a.index_cast(ir.IndexType.get(), offset)]),
                          lambda: buf)
        return fold(a.index_cast(ir.IndexType.get(), count), dst, store)

    return fold(idx(n), tensor.EmptyOp([capacity], ty).result, row)


def import_cache(role, p, *, regions=False):
    """Build a single call in the active MLIR context, before bufferization."""
    dynamic = ir.ShapedType.get_dynamic_size()
    ty = ir.RankedTensorType.get
    byte, word, wide = integer(8), integer(32), integer(64)
    bf = ir.BF16Type.get()
    attrs = {}

    if role == "expand":
        n, capacity = p
        inputs = [ty([n], word)] * 2
        outputs = [ty([capacity], word)]

        def body(ext, seq):
            return [expand(n, capacity, ext, seq)]
    elif role in ("paged", "mapped", "ragged"):
        inputs = [ty([p.lengths], word), ty([dynamic, dynamic], word), ty([dynamic], word)]
        outputs = [ty([p.rows, p.window], word), ty([p.rows], word), ty([p.lengths], word)]
        attrs["mla.page"] = ir.IntegerAttr.get(wide, p.page)

        def body(*args):
            return window(p, *args, role != "paged", role == "ragged")
    elif role == "rotate_pair":
        inputs = [ty([p, 16, 256], bf), ty([p, 1600], bf),
                  ty([dynamic, 64], ir.F32Type.get()), ty([p], wide)]
        outputs = [ty([p, 16, 64], bf), ty([p, 64], bf)]

        def body(query, latent, cs, positions):
            return [rotate_suffix(p, query, cs, positions, 192, query=True),
                    rotate_suffix(p, latent, cs, positions, 1536)]
    elif role in ("parts", "prep", "prep_query", "quant", "store", "scatter"):
        m = p.tokens
        packed = [ty([m, 528], byte), ty([m, 128], byte)]
        if role in ("parts", "prep", "prep_query"):
            inputs = [ty([m, p.hidden + 576], bf), ty([512], bf),
                      ty([dynamic, 64], ir.F32Type.get()), ty([m], wide)]
            attrs["mla.eps"] = ir.FloatAttr.get(ir.F64Type.get(), p.eps)
            attrs["mla.stride"] = ir.IntegerAttr.get(wide, p.stride)
        elif role == "scatter":
            inputs = packed.copy()
        else:
            inputs = [ty([m, 512], bf), ty([m, 64], bf)]
            attrs["mla.rope_stride"] = ir.IntegerAttr.get(wide, p.rope_stride)
        if role in ("parts", "quant"):
            outputs = packed
        else:
            outputs = [ty([dynamic, 656], byte)]
            inputs.extend([outputs[0], ty([m], wide if p.loc64 else word)])
            attrs["mla.cache_stride"] = ir.IntegerAttr.get(wide, p.cache_stride)

        if role == "prep_query":
            inputs.append(ty([m, 16, 256], bf))
            outputs.append(ty([m, 16, 64], bf))

        def body(*args):
            pair = prepare(p, *args[:4]) if role in ("prep", "prep_query", "parts") else args[:2]
            if role != "scatter":
                pair = pack(m, *pair)
            if role == "prep_query":
                updated = scatter(m, *pair, *args[4:6])
                return [updated, rotate_suffix(m, args[6], args[2], args[3], 192, query=True)]
            return pair if role in ("parts", "quant") else [scatter(m, *pair, *args[-2:])]
    else:
        raise ValueError("unknown cache operation")

    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        fn = func.FuncOp(role, (inputs, outputs))
        for key, value in attrs.items():
            fn.attributes[key] = value
    entry = fn.add_entry_block()
    with ir.InsertionPoint(entry):
        if regions:
            compute.register_dialect(ir.Context.current)
            group = ir.Operation.create("aic.compute", results=outputs, regions=1, attributes={
                "op_kind": ir.StringAttr.get("mla_cache"), "origin": ir.StringAttr.get(role)})
            with ir.InsertionPoint(group.regions[0].blocks.append()):
                ir.Operation.create("aic.yield", operands=list(body(*entry.arguments)))
            values = group.results
        else:
            values = body(*entry.arguments)
        func.ReturnOp(values)
    module.operation.verify()
    return module
