"""Validate reduction identities and rounded constants without launching GPU kernels."""

import pytest
import torch
from mlir import ir
from mlir.passmanager import PassManager
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu.common.attention import match_attention
from aic.importer import import_fx
from aic.targets.nvgpu.linalg import mlir_preprocess
from aic.core.errors import PolyUnsupported
from aic.core.linalg import extract


def attention(q, kv):
    scores = torch.bmm(q, kv.transpose(1, 2)) * 0.125
    return torch.bmm(scores.softmax(-1), kv[..., :512])


@pytest.fixture(scope="module", params=[torch.bfloat16, torch.float16])
def source(request):
    args = [torch.zeros(2, 16, 576, dtype=request.param), torch.ones(2, 64, 576, dtype=request.param)]
    return import_fx(make_fx(attention)(*args), args)[0]


def read_program(source, role=None, value=None):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        block = module.body.operations[0].regions[0].blocks[0]
        if role:
            tagged = {ir.StringAttr(op.attributes["aic.tag"]).value.split(":")[1]: op
                      for op in block.operations if "aic.tag" in op.attributes}
            op = tagged[role]
            if role in ("scale", "exp"):
                constant, = (inst for inst in op.regions[0].blocks[0].operations
                             if inst.operation.name == "arith.constant")
            else:
                fill = op.operands[-1].owner
                assert fill.name == "linalg.fill"
                constant = fill.operands[0].owner
            constant.attributes["value"] = ir.FloatAttr.get(constant.results[0].type, value)
        PassManager.parse("builtin.module(linalg-generalize-named-ops)").run(module.operation)
        mlir_preprocess(module)
        return extract(module)


@pytest.mark.parametrize("role,value", [
    ("qk", 1.), ("max", 0.), ("sum", 64.), ("pv", 1.), ("exp", 0.5), ("scale", 0.25),
])
def test_wrong_constant(source, role, value):
    assert match_attention(read_program(source)).scale == 0.125
    with pytest.raises(PolyUnsupported):
        match_attention(read_program(source, role, value))


@pytest.mark.parametrize("count", [0, 2])
def test_fill_count(source, count):
    prog = read_program(source)
    index = next(i for i, st in enumerate(prog.stmts) if st.ins[0].scalar_ssa)
    prog.stmts[index:index + 1] = [prog.stmts[index]] * count
    with pytest.raises(PolyUnsupported):
        match_attention(prog)


def test_gpu_preprocessing_is_opt_in(monkeypatch):
    from aic.targets.nvgpu.linalg import read_linalg

    x = torch.ones(4)
    text, _ = import_fx(make_fx(lambda t: torch.relu(torch.abs(t)))(x), [x], strided=True)
    monkeypatch.delenv("AIC_MLIR_PRE", raising=False)
    assert len(read_linalg(text).stmts) == 2
    monkeypatch.setenv("AIC_MLIR_PRE", "1")
    assert len(read_linalg(text).stmts) == 1
