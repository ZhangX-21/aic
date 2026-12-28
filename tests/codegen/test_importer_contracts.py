"""FX calling conventions, output structure and alias safety at the importer boundary."""

import pytest
import torch

from aic.importer import UnsupportedOp, import_fx
from aic.importer.projection import import_projection
from aic.importer.reinplace import reinplace

aten = torch.ops.aten
trace = torch.fx.symbolic_trace


@pytest.mark.parametrize("regions", [False, True])
def test_keyword_operands(regions):
    x = torch.randn(2, 3)
    w = torch.randn(3, 4)
    b = torch.randn(4)

    def keyword(x, w, b):
        return (aten.add.Tensor(x, other=2.), aten.add.Tensor(x, other=x),
                aten.pow.Tensor_Scalar(x, exponent=2), aten.transpose.int(x, dim1=1, dim0=0),
                aten.mm.default(x, mat2=w), aten.addmm.default(b, mat2=w, mat1=x))

    def positional(x, w, b):
        return (aten.add.Tensor(x, 2.), aten.add.Tensor(x, x),
                aten.pow.Tensor_Scalar(x, 2), aten.transpose.int(x, 0, 1),
                aten.mm.default(x, w), aten.addmm.default(b, x, w))

    args = (x, w, b)
    assert import_fx(trace(keyword), args, compute_regions=regions) == import_fx(
        trace(positional), args, compute_regions=regions)
    with pytest.raises(UnsupportedOp):
        import_fx(trace(lambda x, w: aten.mm.default(x, mat2=w)), (x, w.half()), compute_regions=regions)


@pytest.mark.parametrize("regions", [False, True])
def test_split_results(regions):
    x = torch.empty(0, 3)
    with pytest.raises(UnsupportedOp, match="split list"):
        import_fx(trace(lambda x: (aten.split.Tensor(x, 1),)), [x], compute_regions=regions)
    for size in (0, 1):
        gm = trace(lambda x: aten.split.Tensor(x, size)[0])
        assert gm(x).shape == x.shape
        with pytest.raises(UnsupportedOp, match="empty slice"):
            import_fx(gm, [x], compute_regions=regions)
    gm = trace(lambda x: aten.split.Tensor(x, split_size=2, dim=0)[-1])
    assert import_fx(gm, [torch.empty(3, 4)], compute_regions=regions)[1] == [[1, 4]]
    with pytest.raises(UnsupportedOp, match="index"):
        import_fx(trace(lambda x: aten.split.Tensor(x, 1)[1]), [x], compute_regions=regions)


@pytest.mark.parametrize("fn", [
    lambda x: aten.permute.default(x, [2, 1]),
    lambda x: aten.gelu.default(x, approximate="invalid"),
    lambda x: aten.add.Tensor(x, other=2., alpha=3),
])
def test_invalid_or_unsupported_attributes(fn):
    with pytest.raises(UnsupportedOp):
        import_fx(trace(fn), [torch.randn(2, 3)])


@pytest.mark.parametrize("fn", [
    lambda w, ids: aten.embedding.default(w, ids, 1),
    lambda w, ids: aten.embedding.default(w, ids, padding_idx=1),
])
def test_embedding_padding(fn):
    with pytest.raises(UnsupportedOp):
        import_fx(trace(fn), [torch.randn(2, 3, dtype=torch.bfloat16), torch.tensor([0, 1])])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RMSNorm dtype contract")
def test_cuda_mixed_rms_norm():
    args = [torch.ones(2, 3, device="cuda", dtype=torch.bfloat16), torch.ones(3, device="cuda")]
    import_fx(trace(lambda x, w: aten.rms_norm.default(x, [3], w, 1e-5)), args, strided=True)
    with pytest.raises(UnsupportedOp, match="matching"):
        import_fx(trace(lambda x, w: aten._fused_rms_norm.default(x, [3], w, 1e-5)), args, strided=True)


def test_copy_from_reinterpreted_storage():
    def copy(x):
        aten.copy_.default(x, aten.view.dtype(x, torch.int32))
        return x

    gm = trace(copy)
    x = torch.tensor([1., 2.])
    source, view, *_ = gm.graph.nodes
    source.meta["val"] = x
    view.meta["val"] = x.view(torch.int32)
    torch.testing.assert_close(reinplace(gm)(x.clone()), gm(x.clone()))


@pytest.mark.parametrize("fast", [False, True])
def test_tanh_precision(fast):
    text, _ = import_fx(trace(lambda x: aten.tanh.default(x)), [torch.randn(2, 3)], fast_math=fast)
    assert "math.tanh" in text and "inline_asm" not in text
    assert ("fastmath<afn>" in text) == fast


def test_unknown_projection():
    with pytest.raises(ValueError, match="unknown projection"):
        import_projection("unknown", 1, 128, 128)


def test_copy_from_identical_alias():
    def copy(x):
        aten.copy_.default(x, aten.alias.default(x))
        return x

    gm = trace(copy)
    x = torch.tensor([1., 2.])
    source, alias, *_ = gm.graph.nodes
    source.meta["val"] = alias.meta["val"] = x
    candidate = reinplace(gm)
    assert all(n.target is not aten.copy_.default for n in candidate.graph.nodes)
    assert any(n.target is aten.copy_.default for n in gm.graph.nodes)


def test_invalid_partial_mode():
    from aic.importer.hca.partial import import_partial

    with pytest.raises(ValueError, match="partial mode"):
        import_partial(None, 3, 64, regions=False)


def test_page_table_covers_padding():
    from aic.importer.mla.pmqa import import_pmqa

    pages = torch.empty(2, 1, dtype=torch.int32)
    out = torch.empty(2, 65)
    with pytest.raises(ValueError, match="padded logits"):
        import_pmqa((None, None, None, None, pages, out), regions=False)


@pytest.mark.parametrize("fast", [False, True])
def test_tanh_statement_emission(fast):
    from aic.core.codegen.statement import StatementEmitter
    from aic.core.ir.builder import OpBuilder
    from aic.targets.nvgpu.linalg import read_linalg

    text, _ = import_fx(trace(lambda x: aten.tanh.default(x)), [torch.randn(2, 3)], fast_math=fast)
    stmt, = read_linalg(text).stmts
    builder = OpBuilder()
    StatementEmitter(builder, stmt).emit(["%x"])
    assert ("llvm.intr.tanh" in builder.lines[0]) == fast
    if not fast:
        # An unrelated attribute must not authorize an approximate instruction.
        result, op, operands, sig = stmt.body[0]
        sig = sig.replace(" : ", " {note = #arith.fastmath<afn>} : ")
        stmt.body[0] = result, op, operands, sig
        StatementEmitter(builder, stmt).emit(["%x"])
        assert "llvm.intr.tanh" not in builder.lines[-1]
        assert "note" in builder.lines[-1]
