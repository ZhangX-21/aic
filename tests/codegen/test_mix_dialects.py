"""Verify kernel IR including named buffers, loops and multi-result branches."""

from types import SimpleNamespace

import pytest
from mlir import ir

from aic.core.dtypes import bfloat16, float32, float8_e4m3fn, int32, int64
from aic.core.codegen.nvgpu.sm100.mhc.pre import gen_mhc_pre
from aic.core.codegen.nvgpu.sm100.mhc.head import gen_hc_head
from aic.core.codegen.nvgpu.sm100.mhc.post import gen_mhc_post
from aic.core.codegen.nvgpu.sm100.postmix import gen_postmix_quant
from aic.problems.postmix import PostmixProblem
from aic.targets.nvgpu.common.operators import PostmixMatch
from aic.core.codegen.nvgpu.sm100.split_topk import gen_split_topk
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported
from aic.core.codegen.nvgpu.common.kernel import kernel_module_text


def tensor(shape, dtype=bfloat16):
    return Array("x", list(shape), dtype=dtype)


def fp(*shape):
    return tensor(shape, float32)


def verify(generate, *args, suffix="", **match):
    spec = generate(SimpleNamespace(stmts=[None]), args or match, idx="scope_k3")
    assert spec.name == "scope_k3" + suffix
    with ir.Context():
        module = ir.Module.parse(kernel_module_text([spec])[0])
        assert module.operation.verify()


def test_mhc_post():
    verify(
        gen_mhc_post,
        tensor([8, 512]),
        tensor([8, 4, 512]),
        fp(8, 4, 1),
        fp(8, 4, 4),
        tensor([8, 4, 512]),
    )


@pytest.mark.parametrize("fleet,repeat", [(True, 3), (False, 1)])
def test_mhc_pre(fleet, repeat):
    cfg = dict(
        pre_eps=1e-5, norm_eps=1e-6, rms_eps=1e-5, sink_eps=1e-6, repeat=repeat, fleet=fleet, post_mult=2.0
    )
    verify(
        gen_mhc_pre,
        arrays=[
            fp(2, 8, 24),
            fp(2, 8),
            fp(3),
            fp(24),
            tensor([8, 4, 2048]),
            tensor([2048]),
            fp(8, 4),
            fp(8, 16),
            tensor([8, 2048]),
        ],
        cfg=cfg,
    )


def test_hc_head():
    verify(
        gen_hc_head,
        arrays=[tensor([8, 4, 2048]), fp(4, 8192), fp(1), fp(4), tensor([8, 2048])],
        cfg=dict(norm_eps=1e-6, hc_eps=1e-5),
    )


@pytest.mark.parametrize("rope", [True, False])
def test_postmix(rope):
    arrays = [
        tensor([8, 16, 512]),
        tensor([16, 16]),
        tensor([8, 16, 512], float8_e4m3fn),
        tensor([8, 16, 1], int32),
    ]
    if rope:
        arrays.extend([fp(16, 64), tensor([8], int64)])
    problem = PostmixProblem(8, 16, 512, 16, int64 if rope else None)
    spec = gen_postmix_quant(SimpleNamespace(stmts=[None]), PostmixMatch(problem, tuple(arrays)), idx="scope_k3", chip="sm_100a")
    assert spec.name == ("scope_k3_postmix_rope_quant" if rope else "scope_k3_postmix_quant")
    with ir.Context():
        module = ir.Module.parse(kernel_module_text([spec])[0])
        assert module.operation.verify()


@pytest.mark.parametrize("k,renorm", [(4, True), (1, False)])
def test_split_topk(k, renorm):
    verify(
        gen_split_topk,
        suffix="_split_topk",
        arrays=[
            tensor([8, 512]),
            fp(256),
            fp(256),
            tensor([1], int32),
            fp(8, k),
            tensor([8, k], int32),
            fp(8, 256),
        ],
        k=k,
        renorm=renorm,
    )


launch_protocols = [
    ("sm_80", False),
    ("sm_100a", True),
    ("sm_103a", True),
]


@pytest.mark.parametrize("chip,pdl", launch_protocols)
def test_mhc_post_launch_protocol(chip, pdl):
    args = (tensor([2, 512]), tensor([2, 4, 512]), fp(2, 4, 1), fp(2, 4, 4), tensor([2, 4, 512]))
    prog = SimpleNamespace(stmts=[None])
    if chip == "sm_80":
        from aic.core.codegen.nvgpu.sm100.mhc.post import emit_mhc_post, lower_mhc_post
        from aic.problems.mhc.post import MhcPostProblem
        from aic.sched.nvgpu.sm100.mhc.post import MhcPostSchedule

        with pytest.raises(PolyUnsupported, match="SM100"):
            gen_mhc_post(prog, args, chip=chip)
        # Verify the archived non-PDL schedule as IR only.
        plan = lower_mhc_post(MhcPostProblem(2, 4, 512), MhcPostSchedule(128), args)
        spec = emit_mhc_post(prog, args, 0, plan)
    else:
        spec = gen_mhc_post(prog, args, chip=chip)
    assert spec.pdl is pdl
    assert spec.text.count("nvvm.griddepcontrol") == (2 if pdl else 0)
    with ir.Context():
        assert ir.Module.parse(kernel_module_text([spec])[0]).operation.verify()


@pytest.mark.parametrize("chip,pdl", launch_protocols)
def test_mhc_pre_launch(chip, pdl):
    arrays = [fp(4, 256, 32), fp(4, 256), fp(3), fp(24), tensor([256, 4, 4096]),
              tensor([4096]), fp(256, 4), fp(256, 16), tensor([256, 4096])]
    cfg = dict(pre_eps=1e-6, norm_eps=1e-6, rms_eps=1e-6, sink_eps=1e-6,
               repeat=20, fleet=True, post_mult=2.0)
    prog = SimpleNamespace(stmts=[None])
    if chip == "sm_80":
        from aic.core.codegen.nvgpu.sm100.mhc.pre import emit_mhc_pre, lower_mhc_pre
        from aic.problems.mhc.pre import MhcPreProblem
        from aic.sched.nvgpu.sm100.mhc.pre import MhcPreSchedule

        with pytest.raises(PolyUnsupported, match="SM100"):
            gen_mhc_pre(prog, dict(arrays=arrays, cfg=cfg), chip=chip)
        plan = lower_mhc_pre(MhcPreProblem(256, 4096, 4, **cfg), MhcPreSchedule(256, 4), arrays)
        spec = emit_mhc_pre(prog, arrays, 0, plan)
    else:
        spec = gen_mhc_pre(prog, dict(arrays=arrays, cfg=cfg), chip=chip)
    assert spec.pdl is pdl
    assert spec.text.count("nvvm.griddepcontrol") == (2 if pdl else 0)
    if pdl:
        assert spec.text.index("griddepcontrol wait") < spec.text.index("vector.load")
        assert spec.text.rindex("vector.store") < spec.text.index("griddepcontrol launch_dependents")
    with ir.Context():
        assert ir.Module.parse(kernel_module_text([spec])[0]).operation.verify()
