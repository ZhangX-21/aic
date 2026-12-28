"""Verify promotion, rounding and per-graph typing in the FX importer."""

import pytest
import torch
from mlir import ir
from torch.fx.experimental.proxy_tensor import make_fx

from aic.core.dtypes import bfloat16, float16, float32
from aic.importer import import_fx


def verified(fn, *args, **kwargs):
    text, _ = import_fx(make_fx(fn)(*args), args, **kwargs)
    with ir.Context():
        module = ir.Module.parse(text)
        assert module.operation.verify()
        return str(module)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("integer,cast", [(torch.uint8, "arith.uitofp"), (torch.int32, "arith.sitofp")])
def test_broadcast_rounding(dtype, integer, cast):
    x = torch.randn(3, 4, dtype=dtype)
    y = torch.ones(4, dtype=integer)
    text = verified(lambda a, b: (a + b).float(), x, y)
    assert cast in text
    assert text.count("arith.extf") == 2
    assert text.count("arith.truncf") == 1


@pytest.mark.parametrize("dtype,ty", [(torch.float16, float16), (torch.bfloat16, bfloat16)])
def test_attention_precision(dtype, ty):
    def attention(q, kv):
        scores = torch.bmm(q, kv.transpose(1, 2)) * 0.123456789
        values = torch.ops.aten.slice.Tensor(kv, 2, 0, 512)
        return torch.bmm(torch.softmax(scores, -1), values)

    text = verified(attention, torch.randn(1, 2, 576, dtype=dtype), torch.randn(1, 4, 576, dtype=dtype))
    assert "attn:scale:0" in text
    with ir.Context():
        module = ir.Module.parse(text)
        ops = module.body.operations[0].regions[0].blocks[0].operations
        scale, = [ir.FloatAttr(op.attributes["aic.scalar"]) for op in ops if "aic.scalar" in op.attributes]
        assert scale.type == ir.F32Type.get()
        assert scale.value == torch.tensor(0.123456789, dtype=torch.float32).item()
    assert f"tensor<1x2x512x{ty}>" in text
    assert "arith.extf" not in text
    ordinary = verified(lambda x: x * 2, torch.ones(4))
    assert f"tensor<4x{float32}>" in ordinary
