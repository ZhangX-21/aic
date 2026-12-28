"""SGLang custom-op boundary, inside-sqrt head and a live pre_hc_head."""
import pytest
import torch
import tests.ops.framework  # noqa: F401

from aic import backend
from aic.targets.nvgpu.linalg import read_linalg
from aic.importer import import_fx
from aic.importer.driver import ImportTrace


@pytest.fixture
def ops(monkeypatch):
    monkeypatch.setenv("AIC_HC_TAIL", "1")
    monkeypatch.setenv("AIC_FUSE", "1")
    monkeypatch.setenv("AIC_MLIR_PRE", "0")
    monkeypatch.setenv("AIC_COMPILE_MODE", "auto")
    monkeypatch.delenv("AIC_DISABLE_PASSES", raising=False)
    lib = torch.library.Library("sglang", "FRAGMENT")
    calls = []
    def post(*args):
        calls.append("post")
        return torch.ops.fixture_fx.mhc_post.default(*args)

    def head(*args):
        calls.append("head")
        return torch.ops.fixture_fx.mhc_head.default(*args)

    lib.define("aic_mhc_post(Tensor x, Tensor residual, Tensor post, Tensor comb) -> Tensor")
    lib.define("aic_fused_hc_head(Tensor x, Tensor fn, Tensor scale, Tensor base, float norm_eps, float hc_eps) -> Tensor")
    lib.impl("aic_mhc_post", post, "CompositeExplicitAutograd")
    lib.impl("aic_fused_hc_head", head, "CompositeExplicitAutograd")
    yield calls
    lib._destroy()


def graph(device="cpu", m=2, h=256, live=False, packet=False):
    torch.manual_seed(29)
    g = torch.fx.Graph()
    x, r, p, c, fn, scale, base, w = [g.placeholder(n) for n in "x r p c fn scale base w".split()]
    shapes = [(m, h), (m, 4, h), (m, 4, 1), (m, 4, 4), (4, 4*h), (1,), (4,), (h,)]
    args = [torch.randn(s, device=device, dtype=torch.bfloat16 if i in (0, 1, 7) else torch.float32)
            for i, s in enumerate(shapes)]
    args[4].mul_(0.03)
    post = torch.ops.sglang.aic_mhc_post
    head = torch.ops.sglang.aic_fused_hc_head
    mix = g.call_function(post if packet else post.default, (x, r, p, c))
    mix.meta["example_value"] = args[1]
    y = g.call_function(head if packet else head.default, (mix, fn, scale, base), {"norm_eps": 0.12, "hc_eps": 0.03})
    out = g.call_function(torch.nn.functional.rms_norm, (y, (h,), w, 0.02))
    g.output((out, mix) if live else (out,))
    return torch.fx.GraphModule({}, g), args


@pytest.mark.parametrize("packet", [False, True])
def test_import(ops, packet):
    gm, args = graph(packet=packet)
    trace = ImportTrace()
    text, _ = import_fx(gm, args, strided=True, compute_regions=True, trace=trace)
    prog = read_linalg(text, trace=trace, fuse_special=True)
    assert [g.kind for g in prog.groups] == ["mhc_tail"]
    assert prog.groups[0].children[1].attr("norm_eps") == "0.12"
    assert not ops
    assert len(read_linalg(text + "\n", trace=trace, fuse_special=True).groups) > 1


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
@pytest.mark.parametrize("live", [False, True])
def test_gpu(ops, live):
    gm, args = graph("cuda", h=4096, live=live, packet=True)
    if live:
        # Dynamo retains the identity cast and reads weight.data between head and norm.
        head, rms, output = list(gm.graph.nodes)[-3:]
        head.meta["example_value"] = args[0]
        with gm.graph.inserting_before(rms):
            y = gm.graph.call_method("to", (head, torch.bfloat16))
            weight = gm.graph.call_function(torch._C._autograd._get_data_attr, (rms.args[2],))
            weight.meta["example_value"] = args[-1]
        rms.args = (y, (4096,), weight, 0.02)
        gm.recompile()
    expected = gm(*args)
    ops.clear()
    compiled = backend.compile_special_regions(gm, args)
    assert compiled is not gm and not ops
    actual = compiled(*args)
    assert ops == (["post"] if live else [])
    torch.testing.assert_close(actual[0], expected[0], atol=0.016, rtol=0.008)
    if live:
        assert torch.equal(actual[1], expected[1])
    else:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            assert backend.compile_special_regions(gm, args) is gm
            replayed = compiled(*args)
        args[0].neg_()
        capture.replay()
        assert torch.equal(replayed[0], compiled(*args)[0])


@pytest.mark.parametrize("mode", ["off", "capture", "unsupported", "fp32_weight", "decline", "extra_user", "cast"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_decline_keeps_fx(ops, monkeypatch, mode):
    from aic.targets.nvgpu import direct

    gm, args = graph("cuda", m=17 if mode == "unsupported" else 2)
    if mode == "off":
        monkeypatch.delenv("AIC_HC_TAIL")
    elif mode == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif mode == "fp32_weight":
        args[-1] = args[-1].float()
    elif mode == "decline":
        monkeypatch.setattr(direct, "compile_direct", lambda *args, **kwargs: None)
    elif mode in ("extra_user", "cast"):
        head, rms, output = list(gm.graph.nodes)[-3:]
        if mode == "extra_user":
            output.args = ((rms, head),)
        else:
            head.meta["example_value"] = args[0]
            with gm.graph.inserting_before(rms):
                cast = gm.graph.call_method("to", (head, torch.float32))
            rms.replace_input_with(head, cast)
        gm.recompile()

    compiled = backend.compile_special_regions(gm, args)
    assert compiled is gm and not ops
    compiled(*args)
    assert ops == ["post", "head"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_binding_driver_failure_never_retries(ops, monkeypatch):
    from unittest.mock import Mock
    from aic.targets.nvgpu import runtime as rt

    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("needs SM100")
    gm, args = graph("cuda", h=4096, packet=True)
    driver = Mock()
    driver.cuModuleLoadData.return_value = 700
    monkeypatch.setattr(rt.cuda, "driver", lambda: driver)
    with pytest.raises(RuntimeError, match="cuModuleLoadData failed: 700"):
        backend.compile_special_regions(gm, args)
    driver.cuModuleLoadData.assert_called_once()
    assert not ops


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_launch_failure_never_replays(ops, monkeypatch):
    from aic.targets.nvgpu import direct

    def launch(*args):
        ops.append("launch")
        raise RuntimeError("launch failed")

    monkeypatch.setattr(direct, "compile_direct", lambda *a, **kw: launch)
    gm, args = graph("cuda")
    compiled = backend.compile_special_regions(gm, args)
    with pytest.raises(RuntimeError, match="launch failed"):
        compiled(*args)
    assert ops == ["launch"]


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0), reason="SM100")
def test_aux_stays_outside(ops):
    gm, args = graph("cuda")
    output = list(gm.graph.nodes)[-1]
    residual = list(gm.graph.nodes)[1]
    with gm.graph.inserting_before(output):
        aux = gm.graph.call_method("mean", (residual, 1))
    output.args = ((aux, output.args[0][0]),)
    gm.recompile()
    expected = gm(*args)
    ops.clear()
    compiled = backend.compile_special_regions(gm, args)
    actual = compiled(*args)
    assert not ops and torch.equal(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1], atol=0.016, rtol=0.008)


@pytest.mark.parametrize("live", [False, True])
def test_optional_post_selection(ops, live):
    gm, args = graph(live=live)
    trace = ImportTrace()
    text, _ = import_fx(gm, args, strided=True, compute_regions=True, trace=trace)
    program = read_linalg(text, trace=trace, fuse_special=True)
    tail = program.groups[-1]
    assert tail.kind == "mhc_tail"
    assert [child.kind for child in tail.children] == ([] if live else ["mhc_post"]) + ["mhc_head", "rms_norm"]
    assert trace.imported_group is (None if live else tail)
    assert len(trace.chains) == 1 and not ops


def test_abi_rejects_reordered_placeholders(ops):
    gm, args = graph()
    x, residual = list(gm.graph.nodes)[:2]
    x.prepend(residual)
    args[0], args[1] = args[1], args[0]
    trace = ImportTrace()
    text, _ = import_fx(gm, args, strided=True, compute_regions=True, trace=trace)
    program = read_linalg(text, trace=trace, fuse_special=True)
    assert program.groups[0].kind == "mhc_tail"
    assert trace.imported_group is None


@pytest.mark.parametrize("mode", ["disabled", "unweighted", "implicit_eps", "multi_axis", "tuple"])
def test_tail_requirements(ops, monkeypatch, mode):
    gm, args = graph()
    norm = list(gm.graph.nodes)[-2]
    if mode == "disabled":
        monkeypatch.setenv("AIC_DISABLE_PASSES", "other, hc_tail")
    elif mode == "unweighted":
        norm.args = (*norm.args[:2], None, 0.02)
    elif mode == "implicit_eps":
        norm.args = norm.args[:3]
    elif mode == "multi_axis":
        args[-1] = torch.ones_like(args[0])
        norm.args = (norm.args[0], (2, 256), *norm.args[2:])
    else:
        norm.target = torch.ops.aten._fused_rms_norm.default
    trace = ImportTrace()
    text, _ = import_fx(gm, args, strided=True, compute_regions=True, trace=trace)
    read_linalg(text, trace=trace, fuse_special=True)
    assert not trace.chains and not ops


def test_raw_triton_head_preserves_fx(ops):
    # An opaque launch has no imported mHC Head semantics, even between Post and RMSNorm.
    gm, args = graph()
    head, rms, output = list(gm.graph.nodes)[-3:]
    post, fn, scale, base = head.args
    with gm.graph.inserting_before(head):
        y = gm.graph.call_function(torch.ops.aten.empty_like.default, (post.args[0],))
        gm.graph.call_function(torch.ops.higher_order.triton_kernel_wrapper_mutation, (), dict(
            kernel_idx=0, constant_args_idx=0, grid=[(2, 1, 1)], tma_descriptor_metadata={},
            kwargs=dict(x_ptr=post, fn_ptr=fn, scale_ptr=scale, base_ptr=base, y_ptr=y)))
    rms.replace_input_with(head, y)
    gm.graph.erase_node(head)
    output.args = ((rms, post),)
    gm.graph.lint()
    gm.recompile()
    before = str(gm.graph)
    assert not list(backend._special_windows(gm))
    assert backend._fw_compiler(gm, args) == gm.forward
    assert str(gm.graph) == before and not ops
