from types import SimpleNamespace

import pytest

from aic.core.codegen.nvgpu.sm100.postmix import lower_postmix
from aic.problems.postmix import PostmixProblem
from aic.targets.nvgpu.common.operators import match_postmix_quant
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.postmix import PostmixSchedule, postmix_schedule


def arrays(n):
    def array(*shape):
        return SimpleNamespace(shape=shape, align=16, strides=None)

    return [array(n, 8, 4096), array(64, 64), array(n, 8, 4096), array(n, 8, 8)]


@pytest.mark.parametrize("tokens", [1, 7, 8, 32, 33, 256, 4099])
def test_postmix_geometry(tokens):
    problem = PostmixProblem(tokens, 8, 4096, 64)
    plan = lower_postmix(problem, postmix_schedule(problem), arrays(tokens))
    tiles = 2 if tokens <= 8 else 1
    assert plan.block == (128 // tiles, 1, 1)
    assert plan.grid == (tokens, 4 if tokens <= 128 else 1, tiles)
    assert plan.input_bytes == 64 * 136 * 2 * plan.schedule.stages
    assert plan.smem == plan.input_bytes + (9216 if not plan.schedule.direct_store else 0)


@pytest.mark.parametrize("parts,stages", [(0, 1), (3, 1), (4, 2), (1, 0), (1, 1.5), (True, 1)])
def test_invalid_partition(parts, stages):
    with pytest.raises(PolyUnsupported):
        lower_postmix(PostmixProblem(1, 8, 4096, 64), PostmixSchedule(parts, stages, 2), arrays(1))


def test_misalignment():
    args = arrays(1)
    args[0].align = 8
    problem = PostmixProblem(1, 8, 4096, 64)
    with pytest.raises(PolyUnsupported):
        lower_postmix(problem, postmix_schedule(problem), args)


def test_mismatched_heads():
    out = SimpleNamespace(array=object())
    stmts = [SimpleNamespace(tag=tag, out=out) for tag in ("pmquant:q:64", "pmquant:s:32")]
    with pytest.raises(PolyUnsupported):
        match_postmix_quant(SimpleNamespace(stmts=stmts))


@pytest.mark.parametrize("parts,tiles", [(1, 2), (4, 0), (4, 3)])
def test_invalid_head_tiles(parts, tiles):
    with pytest.raises(PolyUnsupported):
        lower_postmix(PostmixProblem(1, 8, 4096, 64), PostmixSchedule(parts, 1, 2, tiles), arrays(1))


@pytest.mark.parametrize("tags", [
    ["pmquant:q:64"],
    ["pmquant:q:64", "pmquant:s:64", None],
    ["pmquant:s:64", "pmquant:s:64"],
    ["pmquant:q:broken", "pmquant:s:64"],
])
def test_reject_partial_or_composed_placeholders(tags):
    with pytest.raises(PolyUnsupported):
        match_postmix_quant(SimpleNamespace(stmts=[SimpleNamespace(tag=t) for t in tags]))


@pytest.mark.parametrize("role", ["q", "s"])
@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("unresolved", [False, True])
def test_reject_sliced_operands(role, position, unresolved):
    from aic.core.linalg import Operand

    source, mix, codes, scales = arrays(7)
    statements = {}
    for tag, output in (("q", codes), ("s", scales)):
        statements[tag] = SimpleNamespace(tag=f"pmquant:{tag}:64", ins=[Operand(source), Operand(mix)], out=Operand(output))
    statement = statements[role]
    operand = (*statement.ins, statement.out)[position]
    offsets = [1] + [0] * (len(operand.array.shape) - 1)
    if unresolved:
        operand.array.view = (object(), offsets)
    else:
        operand.off = offsets
    with pytest.raises(PolyUnsupported, match="unsliced"):
        match_postmix_quant(SimpleNamespace(stmts=list(statements.values())))


@pytest.mark.parametrize("operand", ["frequencies", "positions"])
def test_rotation_requires_dense_inputs(operand):
    from aic.core.dtypes import int64

    frequencies = SimpleNamespace(shape=[64, 64], align=16, strides=None)
    positions = SimpleNamespace(shape=[7], align=16, strides=None)
    if operand == "frequencies":
        frequencies.strides = [65, 1]
    else:
        positions.strides = [2]
    problem = PostmixProblem(7, 8, 4096, 64, int64)
    with pytest.raises(PolyUnsupported, match="inverse RoPE"):
        lower_postmix(problem, postmix_schedule(problem), [*arrays(7), frequencies, positions])
