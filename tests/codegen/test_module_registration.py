"""Verify external FX fixtures and internal Python computations separately."""
import pytest
import torch

from tests.ops.framework import fp8 as fp8_ops, mhc as mhc_ops, quant as quant_ops, rope as rope_ops, topk as topk_ops


def cases():
    f = torch.ones
    x = f(3, 2, 512, dtype=torch.bfloat16)
    mix = torch.eye(2, dtype=torch.bfloat16)
    freq, pos = f(8, 64), torch.tensor([5, 0, 2])
    a = x[:, 0, :128].contiguous().to(torch.float8_e4m3fn)
    b = a[:1].expand(128, -1).contiguous()
    yield fp8_ops.fp8_block_gemm, (a, b, torch.full((3, 1), 127, dtype=torch.uint8), torch.full((1, 1), 127, dtype=torch.uint8))
    res = f(3, 4, 128, dtype=torch.bfloat16)
    yield mhc_ops.mhc_post, (res[:, 0].contiguous(), res, f(3, 4, 1), f(3, 4, 4))
    yield mhc_ops.mhc_head, (res, f(4, 512), f(1), f(4), 1e-6, 1e-6)
    yield mhc_ops.mhc_pre_big_fuse, (f(2, 3, 24), f(2, 3), f(3), f(24), res, f(128, dtype=torch.bfloat16),
                                     1e-6, 1e-6, 1e-6, 2., 2, 1e-6, False)
    yield quant_ops.group_quant_ue8m0, (x.flatten(1),)
    yield quant_ops.postmix_quant, (x, mix, 2)
    yield quant_ops.postmix_rope_quant, (x, mix, 2, freq, pos)
    yield rope_ops.rope, (x[..., :64].contiguous(), freq, pos, False)
    yield rope_ops.q_norm_rope, (x, freq, pos, 1e-6)
    yield topk_ops.split_topk, (f(3, 16), f(8), f(8), torch.tensor([2], dtype=torch.int32), 2, True)


@pytest.mark.parametrize("op,args", [pytest.param(op, args, id=str(op)) for op, args in cases()])
def test_module_registration(op, args):
    if op is fp8_ops.fp8_block_gemm:
        # SchemaCheckMode uses allclose, unsupported on CPU float8.
        before = [t.view(torch.uint8).clone() for t in args]
        result = op(*args)
        for t, snapshot in zip(args, before, strict=True):
            assert torch.equal(t.view(torch.uint8), snapshot)
            assert result.data_ptr() != t.data_ptr()
        torch.library.opcheck(op, args, test_utils=("test_faketensor",))
    else:
        torch.library.opcheck(op, args, test_utils=("test_schema", "test_faketensor"))


def test_router_ties_and_padding():
    weights, ids, scores = topk_ops.split_topk(
        torch.zeros(2, 16), torch.zeros(8), torch.arange(1, 9).float(),
        torch.tensor([1], dtype=torch.int32), 2, True)
    torch.testing.assert_close(ids, torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32))
    torch.testing.assert_close(weights, torch.tensor([[0.5, 1.0]]).expand(2, 2))
    torch.testing.assert_close(scores, torch.ones(2, 8))


@pytest.mark.parametrize("width", [64, 512])
def test_eager_rotation_rounds_float_input_to_bf16(width):
    op, param = (rope_ops.rope, True) if width == 64 else (rope_ops.q_norm_rope, 1e-6)
    args = (torch.ones(2, 1, width), torch.ones(3, 64), torch.tensor([0, 2]), param)
    assert op(*args).dtype == torch.bfloat16
    torch.library.opcheck(op, args, test_utils=("test_faketensor",))


@pytest.mark.parametrize("op,args", [pytest.param(op, args, id=str(op)) for op, args in cases()])
def test_module_import(op, args):
    from torch.fx.experimental.proxy_tensor import make_fx

    from aic.importer import import_fx
    from aic.importer.common import UnsupportedOp

    tensors = [x for x in args if isinstance(x, torch.Tensor)]

    def invoke(*inputs):
        values = iter(inputs)
        return op(*(next(values) if isinstance(x, torch.Tensor) else x for x in args))

    graph = make_fx(invoke)(*tensors)
    result = invoke(*tensors)
    outputs = result if isinstance(result, tuple) else (result,)
    from aic.importer.driver import ImportTrace

    trace = ImportTrace()
    _, shapes = import_fx(graph, tensors, compute_regions=True, strided=True, trace=trace)
    assert trace.output_dtypes == [x.dtype for x in outputs]
    assert list(map(tuple, shapes)) == [tuple(x.shape) for x in outputs]
    with pytest.raises(UnsupportedOp):
        import_fx(graph, [tensors[0].long(), *tensors[1:]], compute_regions=True, strided=True)


@pytest.mark.parametrize("k", [-1, 0, 8, 9])
def test_router_k_bounds(k):
    from aic.importer import UnsupportedOp, import_fx

    inputs = (torch.zeros(2, 16), torch.zeros(8), torch.ones(8), torch.tensor([2], dtype=torch.int32))
    graph = torch.fx.Graph()
    args = tuple(graph.placeholder(name) for name in ("x", "bias", "scale", "valid"))
    graph.output(graph.call_function(torch.ops.fixture_fx.split_topk.default, (*args, k, True)))
    gm = torch.fx.GraphModule({}, graph)
    if k == 8:
        weights, ids, scores = gm(*inputs)
        assert weights.shape == ids.shape == scores.shape == (2, 8)
        assert ids.tolist() == [list(range(8))] * 2
        torch.library.opcheck(topk_ops.split_topk, (*inputs, k, True),
                              test_utils=("test_schema", "test_faketensor"))
        import_fx(gm, inputs)
    else:
        for device in ("cpu", "meta"):
            with pytest.raises(ValueError, match="topk"):
                gm(*(x.to(device) for x in inputs))
        with pytest.raises(UnsupportedOp):
            import_fx(gm, inputs)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("renorm", [True, False])
def test_router_stable_boundary_and_zero_sum(device, rows, renorm):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.full((rows, 1024), -float("inf"), device=device)
    if rows > 1:
        x[1].fill_(-88.)
        x[2:].normal_()
    bias = torch.zeros(512, device=device)
    bias[20] = 1
    scale = torch.rand(512, device=device)
    count = torch.tensor([rows - 1], device=device, dtype=torch.int32)
    result = topk_ops.split_topk(x, bias, scale, count, 10, renorm)
    score = x[:, :512].sigmoid() + x[:, 512:].sigmoid()
    ids = torch.argsort(score + bias, dim=1, descending=True, stable=True)[:, :10]
    weights = score.gather(1, ids)
    if renorm:
        den = weights.sum(1, keepdim=True)
        weights = weights / torch.where(den != 0, den, torch.ones_like(den))
    weights = weights * scale[ids]
    ids = ids.int()
    ids[-1] = -1
    for actual, expected in zip(result, (weights, ids, score), strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_router_scale_contract(device):
    args = (torch.ones(2, 8, device=device), torch.ones(4, device=device),
            torch.ones(4, dtype=torch.float64, device=device), torch.ones(1, device=device, dtype=torch.int32))
    with pytest.raises(ValueError, match="scale"):
        topk_ops.split_topk(*args, 2, True)


def row_graphs():
    from aic.importer import norm, quant, rope, transform

    row = torch.randn(3, 128)
    for target, args in (
        (norm.layer_norm_fp32, (row.bfloat16(), row[0], row[1], 1e-5)),
        (transform.hadamard, (row, False)),
        (transform.hadamard128, (row, True)),
        (quant.rowwise_fp8_quant, (row,)),
        (quant.weighted_rowwise_fp8_quant, (row, torch.ones(3), 0.25)),
        (rope.rope_neox, (row, torch.ones(8, 64), torch.arange(3), 64)),
    ):
        graph = torch.fx.Graph()
        values = tuple(graph.placeholder(f"x{i}") if isinstance(x, torch.Tensor) else x
                       for i, x in enumerate(args))
        graph.output(graph.call_function(target, values))
        yield torch.fx.GraphModule({}, graph), tuple(x for x in args if isinstance(x, torch.Tensor))


@pytest.mark.parametrize("gm,args", list(row_graphs()))
def test_row_dtype_rejection(gm, args):
    from aic.importer import import_fx, UnsupportedOp

    with pytest.raises(UnsupportedOp):
        import_fx(gm, [args[0].long(), *args[1:]], compute_regions=True, strided=True)


def internal_graphs():
    from aic.importer.hca import input as hca_input
    from aic.importer.mla import decode as mla

    yield from row_graphs()

    row = torch.randn(2, 128, dtype=torch.bfloat16)
    yield hca_input.graph("hca_kvgate"), (row, row.clone())
    yield hca_input.graph("hca_qprep"), (row, torch.randn(1, 64))
    for kind, width in (("mla_qnorm", 1024), ("mla_knorm", 512)):
        x = torch.randn(2, width, dtype=torch.bfloat16)
        yield mla.graph(kind, 1e-6), (x, x[0].clone())
    yield mla.graph("mla_gatequant"), (row, row.clone())
    x = row.reshape(2, 2, 64)
    mix = torch.eye(2, dtype=torch.bfloat16)
    yield mla.graph("mla_mix_outputs"), (mix, x, row.clone())
    yield mla.graph("mla_postmix_gate_quant"), (mix, x.transpose(0, 1).contiguous(), row.clone())
    yield mla.graph("mla_rope"), (x, x[:, :1].contiguous(), torch.randn(3, 64), torch.arange(2))


@pytest.mark.parametrize("gm,args", list(internal_graphs()))
def test_internal_graph_import(gm, args):
    from aic.importer.driver import ImportTrace, import_fx

    trace = ImportTrace()
    text, shapes = import_fx(gm, args, compute_regions=True, strided=True, trace=trace)
    outputs = _outputs(gm(*args))
    assert trace.output_dtypes == [x.dtype for x in outputs]
    assert list(map(tuple, shapes)) == [tuple(x.shape) for x in outputs]
    assert "<function " not in text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("op,args", [*cases(), *internal_graphs()])
def test_eager_graph_replay(op, args):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        inputs = tuple(x.cuda() if isinstance(x, torch.Tensor) else x for x in args)
        expected = op(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = op(*inputs)
        graph.replay()
        for got, ref in zip(_outputs(actual), _outputs(expected), strict=True):
            assert got.dtype == ref.dtype and got.stride() == ref.stride()
            assert torch.equal(got.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8))


def _outputs(result):
    return result if isinstance(result, tuple) else (result,)


def test_internal_graphs_do_not_register_torch_ops():
    for name in ("hca_promote", "hca_dot", "hca_qrotate", "mla_inv_rms", "mla_affine",
                 "mla_token_mix", "mla_gather_mix", "mla_gate", "mla_mx", "mla_gate_outputs",
                 "mla_angles", "mla_rotate"):
        assert not hasattr(torch.ops.aic, name)


def test_hca_separate_angles_require_eager():
    from aic.importer import import_fx, UnsupportedOp
    from aic.importer.hca.input import graph

    inputs = (torch.ones(3, 128, dtype=torch.bfloat16), torch.ones(3, 64))
    with pytest.raises(UnsupportedOp, match="one selected rotary row"):
        import_fx(graph("hca_qprep"), inputs, strided=True, compute_regions=True)
