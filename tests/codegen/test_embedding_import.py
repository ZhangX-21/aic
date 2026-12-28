"""Verify the tagged lookup and materialized expansion before Poly lowering."""

import pytest
import torch
import torch.nn.functional as F
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

from aic.importer import import_fx


@pytest.mark.parametrize("expand", [False, True])
def test_embedding_ir(expand):
    def lookup(ids, table):
        rows = F.embedding(ids, table)
        if expand:
            return rows.unsqueeze(1).expand(-1, 4, -1).contiguous()
        return rows

    args = (torch.arange(7), torch.randn(16, 257, dtype=torch.bfloat16))
    text, _ = import_fx(make_fx(lookup)(*args), args, strided=True)
    with ir.Context():
        module = ir.Module.parse(text)
        assert module.operation.verify()
        ops = list(module.body.operations[0].regions[0].blocks[0].operations)
        tags = [op.attributes["aic.tag"].value for op in ops if "aic.tag" in op.attributes]
        assert tags == (["embed:0", "embed:u", "embed:e4", "embed:c"] if expand else ["embed:0"])


def _program(columns=257, *, regions=False, both=False, fuse=True):
    from aic.targets.nvgpu.linalg import read_linalg

    def lookup(ids, table):
        rows = F.embedding(ids, table)
        copies = rows.unsqueeze(1).expand(-1, 4, -1).contiguous()
        return (rows, copies) if both else copies

    args = (torch.tensor([15, 0, 15]), torch.randn(16, columns, dtype=torch.bfloat16))
    text, _ = import_fx(make_fx(lookup)(*args), args, strided=True, compute_regions=regions)
    return read_linalg(text, fuse_special=fuse)


def test_embedding_compute_chain(monkeypatch):
    from aic.targets.nvgpu.common.operators import match_embedding
    from aic.core.errors import PolyUnsupported

    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.delenv("AIC_MLIR_PRE", raising=False)
    prog = _program(regions=True)
    assert [group.kind for group in prog.groups] == ["embedding_materialized"]
    assert len(prog.groups[0].members) == 4
    assert match_embedding(prog).problem.copies == 4
    for rejected in (_program(regions=True, both=True), _program(regions=True, fuse=False)):
        with pytest.raises(PolyUnsupported):
            match_embedding(rejected)


@pytest.mark.parametrize("change", ["row", "axis", "capture", "broadcast", "singleton"])
def test_embedding_rejects_invalid_semantics(change):
    from aic.targets.nvgpu.common.operators import match_embedding
    from aic.core.errors import PolyUnsupported

    prog = _program(1 if change == "singleton" else 257)
    assert match_embedding(prog) is not None
    lookup = prog.stmts[0]
    indices = lookup.body[-1][2]
    if change == "row":
        indices[1] = indices[2]
    elif change == "axis":
        lookup.index_axes[indices[2]] = 0
    elif change == "capture":
        lookup.captures = ()
    elif change == "broadcast":
        prog.stmts[2].ins[0].dims[1] = 1
    else:
        prog.index_constants[indices[2]] = 1
    with pytest.raises(PolyUnsupported):
        match_embedding(prog)
