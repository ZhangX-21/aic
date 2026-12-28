"""The HCA module needs one verified closed computation per launch."""
import pytest
import torch

from aic.targets.nvgpu.linalg import read_linalg
from aic.fusion.special.hca_input import graph
from aic.importer import import_fx
from aic.importer.hca.cache import import_rows


def selected(text, kind):
    program = read_linalg(text, fuse_special=True)
    return any(g.kind == kind and g.members for g in program.groups)


@pytest.mark.parametrize("kind,outputs", [
    ("hca_compress", 2), ("hca_write", 2), ("hca_store", 4), ("hca_qkv", 6), ("hca_qnorm", 7),
])
@pytest.mark.parametrize("rows", [1, 8])
def test_cache_region(kind, outputs, rows, monkeypatch):
    stride = 1600 if kind in ("hca_qkv", "hca_qnorm") else 512
    text = import_rows(kind, rows, stride, 1e-6, 1e-6)
    program = read_linalg(text, fuse_special=True)
    group, = program.groups
    assert group.kind == kind and len(group.members) == 2
    assert group.stmts == tuple(program.stmts) and len(group.outputs) == outputs
    src, dst = {"hca_write": ("cmpi ne", "cmpi eq"),
                "hca_compress": ("cmpi ult", "cmpi ule")}.get(kind, ("arith.divf", "arith.mulf"))
    changed = text.replace(src, dst, 1)
    assert changed != text and not selected(changed, kind)
    monkeypatch.setenv("AIC_FUSE", "0")
    assert not selected(text, kind)


@pytest.mark.parametrize("kind", ["hca_qprep", "hca_kvgate"])
def test_full_output(kind):
    gm = graph(kind)
    specs = ([(torch.bfloat16, (16, 512)), (torch.float32, (1, 64))]
             if kind == "hca_qprep" else [(torch.bfloat16, (8, 4096)), (torch.bfloat16, (1024, 4096))])
    inputs = [torch.empty(shape, dtype=dt, device="meta") for dt, shape in specs]

    def ir():
        return import_fx(gm, inputs, strided=True, compute_regions=True)[0]

    assert selected(ir(), kind)
    assert not selected(ir().replace("arith.mulf", "arith.addf", 1), kind)
    first, last, output = list(gm.graph.nodes)[-3:]
    output.args = ((last, last),)
    assert not selected(ir(), kind)
    output.args = ((first, last),)
    assert not selected(ir(), kind)


@pytest.mark.parametrize("kind", ["hca_compress", "hca_write", "hca_store", "hca_qkv", "hca_qnorm"])
def test_no_partial_store(kind):
    text = import_rows(kind, 3, 1536 if kind in ("hca_qkv", "hca_qnorm") else 512, 1e-6, 1e-6)
    stores = [line for line in text.splitlines(True) if "materialize_in_destination" in line]
    # Dropping a mask, slot or a scale destination invalidates the entire call.
    for store in stores:
        assert not selected(text.replace(store, ""), kind)


@pytest.mark.parametrize("kind", ["hca_qprep", "hca_kvgate"])
def test_extra_consumer(kind):
    gm = graph(kind)
    first, last, output = list(gm.graph.nodes)[-3:]
    with gm.graph.inserting_before(output):
        other = gm.graph.call_function(last.target, last.args)
    output.args = ((last, other),)
    assert len(first.users) == 2
    dtype = torch.bfloat16
    args = ([torch.empty(16, 512, dtype=dtype, device="meta"), torch.empty(1, 64, device="meta")] if kind == "hca_qprep" else
            [torch.empty(n, 4096, dtype=dtype, device="meta") for n in (2, 1024)])
    text, _ = import_fx(gm, args, strided=True, compute_regions=True)
    assert not selected(text, kind)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_disabled_fusion_falls_back_once(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from aic.integration.sglang import c128_adapter

    monkeypatch.setenv("AIC_FUSE", "0")
    monkeypatch.setattr(c128_adapter, "_C128", c128_adapter.C128())
    plan = SimpleNamespace(compress_ratio=128, is_decode=False,
                           plan_c=torch.zeros(1, 16, dtype=torch.uint8, device="cuda"),
                           plan_w=torch.zeros(1, 8, dtype=torch.uint8, device="cuda"))
    state = torch.zeros(1, 128, 1024, device="cuda")
    x = torch.ones(1, 1024, device="cuda")
    bias = torch.zeros(128, 512, device="cuda")
    original = Mock()
    result = c128_adapter._c128_forward(original, state, x, bias, plan, head_dim=512, compress_ratio=128)
    original.assert_called_once_with(state, x, bias, plan, head_dim=512, compress_ratio=128, out=None, is_online=False)
    assert result is original.return_value and not state.count_nonzero()


def test_qprep_selected_row_before_and_after_fusion(tmp_path):
    from mlir import ir
    from aic.core.dialects.compute import register_dialect
    from aic.importer import UnsupportedOp

    gm = graph("hca_qprep")
    q = torch.empty(16, 512, dtype=torch.bfloat16, device="meta")
    angles = torch.empty(1, 64, dtype=torch.float32, device="meta")
    with pytest.raises(UnsupportedOp):
        import_fx(gm, [q, angles.expand(2, 64).contiguous()], strided=True, compute_regions=True)
    text, _ = import_fx(gm, [q, angles], strided=True, compute_regions=True)
    read_linalg(text, fuse_special=True, dump_dir=tmp_path)

    def walk(op):
        yield op.operation
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    yield from walk(child)

    with ir.Context() as ctx:
        register_dialect(ctx)
        for source in (text, (tmp_path / "1_fused.mlir").read_text()):
            module = ir.Module.parse(source)
            reads = [op for op in walk(module.operation) if op.name == "tensor.extract"
                     and str(op.operands[0].type) == "tensor<1x64xf32>"]
            assert len(reads) == 2
            for read in reads:
                index = read.operands[1].owner
                assert index.operation.name == "arith.constant"
                assert ir.IntegerAttr(index.attributes["value"]).value == 0


def test_qnorm_binding_uses_logical_input(monkeypatch):
    from aic.module.hca import qnorm
    from aic.problems.hca.qkv_prep import QkvPrepProblem

    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(qnorm, "QkvPrep", lambda *args: type("Prep", (), {"eps": args[1:]}))
    monkeypatch.setattr(qnorm, "bind_rows", lambda *args: calls.append(args) or (None, None, None))
    qnorm.QNormUp(3, 1600)
    assert calls == [("hca_qnorm", QkvPrepProblem(3, 1024, 1600), (1e-6, 1e-6))]
