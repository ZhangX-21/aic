"""Verify destination-passing FP8 imports, including the order of the scale products."""

import pytest
import torch
from mlir import ir

from aic.importer import UnsupportedOp, import_fx
from aic.importer.driver import ImportTrace
from tests.ops.framework.fp8 import fp8_block_gemm


def fp8_graph(mode):
    graph = torch.fx.Graph()
    a, b, sa, sb = [graph.placeholder(name) for name in ("a", "b", "sa", "sb")]
    if mode == "block":
        from torch.fx.experimental.proxy_tensor import make_fx

        scales = (
            torch.full((256, 4), 127, dtype=torch.uint8),
            torch.full((1, 4), 127, dtype=torch.uint8),
        )
    else:
        bt = graph.call_function(torch.ops.aten.t.default, (b,))
        out = graph.call_function(
            torch.ops.aten._scaled_mm.default, (a, bt, sa, sb, None, None, torch.bfloat16)
        )
        scales = (
            (torch.empty(()), torch.empty(()))
            if mode == "tensor"
            else (torch.empty(256, 1), torch.empty(1, 128))
        )
    args = (
        torch.zeros(256, 512, dtype=torch.float8_e4m3fn),
        torch.zeros(128, 512, dtype=torch.float8_e4m3fn),
        *scales,
    )
    if mode == "block":
        return make_fx(fp8_block_gemm)(*args), args
    graph.output(out)
    return torch.fx.GraphModule({}, graph), args


@pytest.mark.parametrize("mode", ["tensor", "row", "block"])
def test_fp8_module(mode):
    graph, inputs = fp8_graph(mode)
    text, shapes = import_fx(graph, inputs, func_name="scaled")
    assert shapes == [[256, 128]]
    with ir.Context():
        module = ir.Module.parse(text)
        assert module.operation.verify()
        fn = module.body.operations[0]
        assert fn.attributes["sym_name"].value == "scaled"
        assert "llvm.emit_c_interface" in fn.attributes
        block = fn.regions[0].blocks[0]
        assert len(block.arguments) == 5
        ops = [op for op in block.operations if "aic.tag" in op.attributes]
        assert [op.attributes["aic.tag"].value for op in ops] == [
            "fp8gemm:mm:0",
            f"fp8gemm:scale-{mode}:0",
        ]
        region = ops[1].regions[0].blocks[0]
        first = region.operations[0]
        start = 1 if mode == "tensor" else 0
        count = 1 if mode == "block" else 2
        assert list(first.operands) == list(region.arguments)[start : start + count]


@pytest.mark.parametrize("mode", ["tensor", "row", "block"])
@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_fp8_program(mode, regions, strided):
    """Exercise the actual runtime, including block scale packing, without FX fallback."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    from aic.targets.nvgpu.program import GpuProgram

    graph, inputs = fp8_graph(mode)
    def layout(x):
        return x.new_empty((*x.shape, 2))[..., 0].copy_(x) if strided and x.ndim else x

    inputs = tuple(layout(x) for x in inputs)
    text, shapes = import_fx(graph, inputs, func_name="scaled", strided=strided, compute_regions=regions)
    program = GpuProgram(text, shapes, chip="sm_100a")
    raw = ["fp8_gemm"] if mode == "block" else ["transpose", "scaled_mm"]
    assert [g.kind for g in program.prog.groups] == (raw if regions else [])
    assert program.specialized.info["scales"] == mode
    with pytest.raises(ValueError, match="allocate their own outputs"):
        program(*inputs, out=[])
    rng = torch.Generator().manual_seed(17)
    a, b, sa, sb = [
        torch.randint(-2, 3, x.shape, generator=rng).to(device="cuda", dtype=x.dtype)
        if i < 2 else torch.randint(126, 129, x.shape, generator=rng).to(device="cuda", dtype=x.dtype)
        for i, x in enumerate(inputs)
    ]
    if mode == "block":
        expected = fp8_block_gemm(a, b, sa, sb)
    else:
        sa, sb = torch.exp2(sa - 127), torch.exp2(sb - 127)
        expected = ((a.float() @ b.float().T) * sa * sb).bfloat16()
    result, = program(*(layout(x) for x in (a, b, sa, sb)))
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mutation", ["bias", "axis", "value", "zero", "order"])
def test_reject_invalid_block_decode(mutation):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.sm100.tc100 import match_fp8_gemm
    from aic.core.errors import PolyUnsupported

    graph, inputs = fp8_graph("block")
    text, _ = import_fx(graph, inputs, func_name="scaled")
    program = read_linalg(text)
    assert match_fp8_gemm(program)["scales"] == "block"
    fill, lhs, rhs, mm, cast = program.stmts
    assert [op.dims for op in lhs.ins] == [[0, 1, 2], [0, 1]]
    assert [op.dims for op in rhs.ins] == [[0, 1, 2, 3], [0, 2]]
    assert len(cast.ins) == 1
    if mutation == "bias":
        program.float_constants[lhs.body[1][2][1]] = ("f32", 126.0)
    elif mutation == "axis":
        rhs.ins[1].dims = [0, 3]
    elif mutation == "value":
        lhs.yield_name = lhs.body[3][0]
    elif mutation == "order":
        program.stmts[0], program.stmts[3] = mm, fill
    else:
        program.float_constants[fill.ins[0].scalar_ssa] = ("f32", 1.0)
    with pytest.raises(PolyUnsupported):
        match_fp8_gemm(program)


def test_fp8_wide_load_offsets():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    from aic.targets.nvgpu.sm100.fp8_mma import Fp8MmaGemm

    kernel = Fp8MmaGemm(128, 128, 512, scaled="row", tile=(16, 8, 128))
    a, b = [torch.ones(128 * 512 + 16, device="cuda", dtype=torch.float8_e4m3fn)[16:].view(128, 512)
            for _ in range(2)]
    sa = torch.ones(128, 1, device="cuda")
    sb = torch.arange(129, dtype=torch.float32, device="cuda")[1:].view(1, 128)
    result = kernel(a, b, sa, sb)
    torch.testing.assert_close(result, (512 * sa * sb).bfloat16(), atol=0, rtol=0)


def test_wide_schedule_bounds():
    from aic.core.errors import PolyUnsupported
    from aic.sched.ir import fp8_gemm_mma
    from aic.core.codegen.nvgpu.matmul.tcgen05.fp8_lowering import validate_fp8
    from aic.sched.nvgpu.sm100.matmul.fp8 import decode_fp8

    def check(program, shape):
        validate_fp8(decode_fp8(program), shape)

    schedule = fp8_gemm_mma(wide_loads=True)
    check(schedule, (128, 128, 512))
    with pytest.raises(PolyUnsupported):
        check(schedule, (128, 128, 448))


@pytest.mark.parametrize("rows,cols", [(128, 128), (256, 128), (128, 256)])
@pytest.mark.parametrize("mode", ["tensor", "row"])
def test_wide_load_precision(rows, cols, mode):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    from aic.targets.nvgpu.sm100.fp8_mma import Fp8MmaGemm

    rng = torch.Generator().manual_seed(42)
    a, b = [torch.randn(n, 512, generator=rng).to(device="cuda", dtype=torch.float8_e4m3fn)
            for n in (rows, cols)]
    shapes = ((), ()) if mode == "tensor" else ((rows, 1), (1, cols))
    sa, sb = [(torch.rand(shape, generator=rng) + 0.5).cuda() for shape in shapes]
    expected = torch._scaled_mm(a, b.T, sa, sb, out_dtype=torch.bfloat16)
    actual = Fp8MmaGemm(rows, cols, 512, scaled=mode, tile=(16, 8, 128))(a, b, sa, sb)
    assert (actual.float() - expected.float()).abs().max() < 0.01 * expected.float().abs().max()


@pytest.mark.parametrize("route", ["warp", "cta", "pair"])
def test_fp8_dialect_codegen(route):
    from aic.core.codegen.nvgpu.common.kernel import module
    from aic.core.codegen.nvgpu.matmul.tcgen05.fp8 import gen_fp8_gemm_sm100
    from aic.core.codegen.nvgpu.matmul.tcgen05.persistent import emit_persistent_cta_pair_gemm
    from aic.targets.nvgpu.sm100.fp8_mma import gen_fp8_gemm_mma

    if route == "warp":
        spec = gen_fp8_gemm_mma(256, 128, 512, scaled="row", tile=(16, 8, 128))
    elif route == "cta":
        spec = gen_fp8_gemm_sm100(256, 128, 512, 128, scaled="row")
    else:
        spec = emit_persistent_cta_pair_gemm(256, 128, 512, 128, 4, 1, "pair", scaled="block")
    text = module([spec[1]])
    assert "inline_asm" not in text
    if route == "warp":
        assert text.count("nvvm.griddepcontrol") == 2
        assert "nvvm.mma.sync" in text
    else:
        assert "nvvm.tcgen05.mma" in text
    with ir.Context():
        assert ir.Module.parse(text).operation.verify()


def test_block_scaling_requires_pair():
    """A schedule override must never silently drop the block scales."""
    from aic.core.codegen.nvgpu.matmul.tcgen05.fp8 import gen_fp8_gemm_sm100
    from aic.targets.nvgpu.sm100.fp8_mma import gen_fp8_gemm_mma
    from aic.core.errors import PolyUnsupported

    for generate in (gen_fp8_gemm_mma, gen_fp8_gemm_sm100):
        with pytest.raises(PolyUnsupported, match="tensor or row"):
            generate(256, 256, 512, scaled="block")


@pytest.mark.parametrize("mode", ["tensor", "row", "block"])
@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("case", ["repeat", "extra", "other", "consumer", "single"])
def test_fp8_output_contract(mode, regions, case):
    from aic.targets.nvgpu.program import GpuProgram
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.core.errors import PolyUnsupported

    graph, inputs = fp8_graph(mode)
    output = next(n for n in graph.graph.nodes if n.op == "output")
    result = output.args[0]
    arg = next(iter(graph.graph.nodes))
    if case == "consumer":
        with graph.graph.inserting_before(output):
            extra = graph.graph.call_function(torch.ops.aten.t.default, (result,))
        output.args = ((result, extra),)
    else:
        output.args = ({"repeat": (result, result), "extra": (arg, result),
                        "other": arg, "single": (result,)}[case],)
    graph.graph.lint()
    graph.recompile()
    trace = ImportTrace()
    text, shapes = import_fx(graph, inputs, compute_regions=regions, trace=trace)
    calls = [n for n in graph.graph.nodes if n.op == "call_function"]
    assert trace.text == text and trace.nodes == (calls if regions else [])
    if case != "single":
        assert trace.closed_call() is None
        with pytest.raises(PolyUnsupported):
            GpuProgram(text, shapes, chip="sm_100a")
        with pytest.raises(PolyUnsupported):
            GpuProgram(read_linalg(text, fuse_special=True, trace=trace), shapes, chip="sm_100a")
        return
    assert shapes == [[256, 128]]
    prog = read_linalg(text, fuse_special=True, trace=trace)
    assert [g.kind for g in prog.groups] == (["fp8_gemm"] if regions else [])


@pytest.mark.parametrize("m,k,wide", [(256, 512, True), (272, 512, False), (256, 256, False)])
def test_fp8_schedule_load_boundary(monkeypatch, m, k, wide):
    from aic.sched.nvgpu.sm100.matmul import fp8

    monkeypatch.delenv("AIC_FP8_SCHED", raising=False)
    monkeypatch.setattr(fp8, "select_fp8_gemm", lambda *args: (16, 1, 0))
    plan, pairs = fp8.fp8_schedule(dict(M=m, N=128, K=k, scales="tensor"), 152)
    assert pairs is None
    assert plan.tile == ((16, 8, 128) if wide else (16, 16, 64))


@pytest.mark.parametrize("regions", [False, True])
def test_block_scale_offset_reuse(regions):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100")
    from aic.targets.nvgpu.program import GpuProgram
    from aic.targets.nvgpu.sm100.tc100_tma import pack_scales

    graph, inputs = fp8_graph("block")
    text, shapes = import_fx(graph, inputs, compute_regions=regions)
    program = GpuProgram(text, shapes, chip="sm_100a")
    rng = torch.Generator().manual_seed(17)
    args = [torch.randint(-2, 3, x.shape, generator=rng).to("cuda", x.dtype) if i < 2
            else torch.randint(126, 129, x.shape, generator=rng).to("cuda", x.dtype)
            for i, x in enumerate(inputs)]
    expected = fp8_block_gemm(*args)
    for index in (2, 3):
        scale = args[index]
        assert pack_scales(scale).data_ptr() == scale.data_ptr()
        for offset in (0, 1, 0, 2, 0, 3, 0):
            trial = args.copy()
            if offset:
                storage = scale.new_empty(scale.numel() + offset)
                trial[index] = storage[offset:].view_as(scale).copy_(scale.flip(-1))
            reference = fp8_block_gemm(*trial) if offset else expected
            torch.testing.assert_close(program(*trial)[0], reference, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["tensor", "row", "block"])
@pytest.mark.parametrize("regions", [False, True])
def test_fp8_imported_roles(mode, regions, monkeypatch):
    from aic.targets.nvgpu.common import operators
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.core.errors import PolyUnsupported

    graph, inputs = fp8_graph(mode)
    if mode != "block":
        a, _, sa, sb, bt, mm, _ = graph.graph.nodes
        mm.args = (a, bt, sb, sa)
        mm.kwargs = {"out_dtype": torch.bfloat16}
        inputs = (*inputs[:2], inputs[3], inputs[2])
    trace = ImportTrace()
    text, _ = import_fx(graph, inputs, compute_regions=regions, trace=trace)
    prog = read_linalg(text, fuse_special=True, trace=trace)
    with monkeypatch.context() as patch:
        patch.setattr(operators, "call_source", lambda *args: pytest.fail("unexpected replay"))
        info = operators.match_fp8_gemm(prog)
        assert (info["sa"], info["sb"]) == ((2, 3) if mode == "block" else (3, 2))
    prog.stmts[-1].yield_name = "invalid"
    with pytest.raises(PolyUnsupported):
        operators.match_fp8_gemm(prog)


@pytest.mark.parametrize("option", [{"use_fast_accum": True}, {"bias": 1}, {"scale_result": 1},
                                    {"out_dtype": torch.float16}])
def test_scaled_mm_unsupported_options(option):
    graph, inputs = fp8_graph("tensor")
    mm = next(n for n in graph.graph.nodes if n.target is torch.ops.aten._scaled_mm.default)
    mm.args = mm.args[:4]
    mm.kwargs = {"out_dtype": torch.bfloat16, **option}
    with pytest.raises(UnsupportedOp):
        import_fx(graph, inputs)


def test_fp8_transpose_is_independent():
    graph, inputs = fp8_graph("tensor")
    *_, bt, mm, output = graph.graph.nodes
    output.args = (bt,)
    graph.graph.eliminate_dead_code()
    trace = ImportTrace()
    _, shapes = import_fx(graph, inputs, compute_regions=True, trace=trace)
    assert shapes == [[512, 128]] and trace.nodes == [bt]
    assert trace.closed_call() is None


@pytest.mark.parametrize("regions", [False, True])
def test_scaled_mm_shared_transpose(regions):
    from aic.targets.nvgpu.program import GpuProgram
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.core.errors import PolyUnsupported

    graph, inputs = fp8_graph("row")
    *_, bt, mm, output = graph.graph.nodes
    output.args = ((mm, bt),)
    trace = ImportTrace()
    text, shapes = import_fx(graph, inputs, compute_regions=regions, trace=trace)
    prog = read_linalg(text, fuse_special=True, trace=trace)
    assert trace.closed_call() is None
    assert all(g.kind != "fp8_gemm" for g in prog.groups)
    with pytest.raises(PolyUnsupported):
        GpuProgram(prog, shapes, chip="sm_100a")


@pytest.mark.parametrize("count", [3, 5])
def test_fp8_input_count(count):
    graph, inputs = fp8_graph("tensor")
    with pytest.raises(UnsupportedOp):
        import_fx(graph, (inputs + inputs[:1])[:count])
