"""Postmix must consume the complete original call or decline it before launch."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from aic.targets.nvgpu.linalg import read_linalg
from aic.targets.nvgpu.common.operators import match_postmix_quant, match_postmix_rope_quant
from aic.importer import UnsupportedOp, import_fx
from tests.ops.framework.quant import postmix_quant, postmix_rope_quant
from aic.core.errors import PolyUnsupported
from aic.targets.nvgpu.poly import build_gpu_module


def graph(rope, heads=64, device="cpu"):
    args = (torch.ones(2, 8, 4096, dtype=torch.bfloat16, device=device),
            torch.eye(heads, dtype=torch.bfloat16, device=device))
    if rope:
        args += (torch.randn(4, 64, device=device), torch.tensor([-1, 0], device=device))

    def call(x, mix, *rotation):
        return (postmix_rope_quant if rope else postmix_quant)(x, mix, heads, *rotation)

    return make_fx(call)(*args), args


def program(gm, args, regions):
    text, _ = import_fx(gm, args, strided=True, compute_regions=regions)
    assert ('"aic.compute"' in text) == regions
    return read_linalg(text, fuse_special=True, chip="sm_100a")


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("rope", [True, False])
def test_postmix_program(rope, regions):
    prog = program(*graph(rope), regions)
    assert [st.bounds for st in prog.stmts if "reduction" in st.iters] == [
        [2, 64, 512, 64], [2, 8, 8, 4, 128], [2, 8, 8, 4]]
    text, specs = build_gpu_module(prog, chip="sm_100a")
    assert len(specs) == 1 and specs[0].name.endswith("postmix_rope_quant" if rope else "postmix_quant")
    assert "inline_asm" not in text and all(a.is_arg for a in prog.arrays)
    assert len(prog.arrays) == len(prog.func_args)


@pytest.mark.parametrize("regions", [True, False])
@pytest.mark.parametrize("rope", [True, False])
def test_output_contract(regions, rope):
    gm, args = graph(rope)
    result = next(n for n in gm.graph.nodes if n.op == "output")
    q, s = result.args[0]
    for outputs in ((q,), (s,), (s, q), (q, q), (q, s, q)):
        result.args = (outputs,)
        with pytest.raises(PolyUnsupported):
            build_gpu_module(program(gm, args, regions), chip="sm_100a")
    with gm.graph.inserting_before(result):
        other = gm.graph.call_function(torch.ops.aten.add.Tensor, (s, s))
    result.args = (q, s, other),
    with pytest.raises((PolyUnsupported, UnsupportedOp)):
        build_gpu_module(program(gm, args, regions), chip="sm_100a")


@pytest.mark.parametrize("change", ["frequency", "rotation", "weight", "accumulator", "round", "max", "scale",
                                    "alias", "shift", "offset", "consumer", "copy", "shape", "stride", "target"])
def test_reject_altered_program(change):
    prog = program(*graph(True), False)
    rot, init, dot, cast, mag, zero, reduce, exp, inv, code, clear, pack = prog.stmts
    assert match_postmix_rope_quant(prog)
    if change == "frequency":
        rot.captures = rot.captures[::-1]
    elif change == "rotation":
        rot.body.pop()
    elif change == "weight":
        dot.ins[0].dims.reverse()
    elif change == "accumulator":
        init.ins[0].scalar_ssa = None
    elif change == "round":
        cast.yield_name = cast.in_args[0]
    elif change == "max":
        reduce.body.clear()
    elif change == "scale":
        code.ins[1].array.alias_of = mag.out.array
    elif change == "alias":
        mag.ins[0].array.alias_of.alias_of = rot.out.array
    elif change == "shift":
        pack.index_axes.clear()
    elif change == "offset":
        dot.ins[1].off = [1, 0, 0]
    elif change == "consumer":
        prog.stmts.append(cast)
    elif change == "copy":
        prog.copies.append((code.out.array, "%out"))
    elif change == "shape":
        dot.bounds[-1] -= 1
    elif change == "stride":
        pack.out.array.strides = None
    with pytest.raises(PolyUnsupported):
        build_gpu_module(prog, chip="sm_80" if change == "target" else "sm_100a")


@pytest.mark.parametrize("rope", [False, True])
def test_non_native_head_width(rope):
    prog = program(*graph(rope, heads=32), True)
    match = (match_postmix_rope_quant if rope else match_postmix_quant)(prog)
    assert match.problem.head_dim == 1024
    with pytest.raises(PolyUnsupported, match="shape"):
        build_gpu_module(prog, chip="sm_100a")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("regions", ["0", "1"])
@pytest.mark.parametrize("rope", [False, True])
def test_original_call_once(rope, regions, monkeypatch):
    from aic.backend import _fw_compiler

    monkeypatch.setenv("AIC_COMPUTE_REGIONS", regions)
    gm, args = graph(rope, heads=32, device="cuda")
    runner = _fw_compiler(gm, args)
    assert runner == gm.forward
    from torch.utils._python_dispatch import TorchDispatchMode

    class CountCalls(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == target:
                self.calls += 1
            return func(*args, **(kwargs or {}))

    target = torch.ops.fixture_fx.postmix_rope_quant.default if rope else torch.ops.fixture_fx.postmix_quant.default
    with CountCalls() as counter:
        actual = runner(*args)
    assert counter.calls == 1
    for got, expected in zip(actual, gm(*args), strict=True):
        assert got.stride() == expected.stride()
        assert torch.equal(got.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_sglang_postmix_packed_layout():
    from aic.importer.driver import ImportTrace
    from aic.importer.quant import POSTMIX_QUANT
    from aic.importer.registry import lookup

    lib = torch.library.Library("sglang", "FRAGMENT")
    lib.define("aic_postmix_quant(Tensor x, Tensor mix, int num_heads) -> (Tensor, Tensor)")
    try:
        target = torch.ops.sglang.aic_postmix_quant.default
        assert lookup(target) is POSTMIX_QUANT
        gm, args = graph(False)
        node = next(n for n in gm.graph.nodes if n.op == "call_function")
        node.target = target
        gm.recompile()
        with pytest.raises(UnsupportedOp, match="packed scales"):
            import_fx(gm, args, strided=True)
        inputs = [v.to("meta") for v in args]
        trace = ImportTrace()
        text, _ = import_fx(gm, inputs, strided=True, compute_regions=True, trace=trace)
        assert trace.output_dtypes == [torch.float8_e4m3fn, torch.int32]
        assert match_postmix_quant(read_linalg(text, trace=trace))
        node.meta["val"] = (inputs[0].to(torch.float8_e4m3fn), inputs[1].float())
        with pytest.raises(UnsupportedOp, match="packed scales"):
            import_fx(gm, inputs, strided=True)
    finally:
        lib._destroy()
