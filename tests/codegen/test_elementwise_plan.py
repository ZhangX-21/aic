import pytest

from aic.core.codegen.nvgpu.generic.elementwise import emit_elementwise, extract_elementwise
from aic.core.codegen.nvgpu.generic.elementwise_lowering import (
    launch_geometry,
    legal_width,
    lower_elementwise,
)
from aic.core.codegen.layout import AccessKind
from aic.core.dtypes import bfloat16, float32
from aic.problems.elementwise import ElementwiseProblem
from aic.core.linalg import Array, Operand, Program, Stmt
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.common.elementwise import ElementwiseSchedule, elementwise_schedule


@pytest.mark.parametrize(
    "shape,width", [((29,), 1), ((7, 8192), 8), ((3, 17, 132), 4), ((5, 2, 9, 3), 1)]
)
def test_iteration_domain(shape, width):
    problem = ElementwiseProblem(shape, tuple(range(len(shape))), (bfloat16,), bfloat16)
    schedule = elementwise_schedule(problem, (32, 8), width)
    grid, guarded = launch_geometry(problem, schedule)
    assert schedule.axes == tuple(reversed(problem.parallel[-3:]))
    for axis, dim in enumerate(schedule.axes):
        span = schedule.tiles[axis] * (width if axis == 0 else 1)
        assert (dim in guarded) == bool(shape[dim] % span)
        assert (grid[axis] - 1) * span < shape[dim] <= grid[axis] * span


@pytest.mark.parametrize(
    "axes,tiles,width", [
        ((), (32, 1, 1), 1), ((0,), (32, 2, 1), 1), ((0,), (32, 1, 1), 3),
        ((False,), (32, 1, 1), 1), ((0,), (32, True, 1), 1),
    ]
)
def test_invalid_elementwise_mapping(axes, tiles, width):
    p = ElementwiseProblem((96,), (0,), (bfloat16,), bfloat16)
    with pytest.raises(PolyUnsupported):
        launch_geometry(p, ElementwiseSchedule(axes, tiles, width))


def _statement(columns=264):
    shape = [9, columns]
    return Stmt(
        name="pointwise",
        ndim=2,
        bounds=shape,
        iters=["parallel", "parallel"],
        ins=[
            Operand(Array("x", shape, dtype=bfloat16), dims=[0, 1]),
            Operand(Array("w", [columns], dtype=float32), dims=[1]),
            Operand(Array("row", [9], dtype=float32), dims=[0]),
            Operand(scalar_ssa="constant"),
        ],
        out=Operand(Array("out", shape, dtype=bfloat16), dims=[0, 1]),
        out_read=False,
        body=[],
        yield_name="x",
        in_args=["x", "w", "row", "constant"],
        out_arg="out",
    )


def _plan(st):
    problem = extract_elementwise(st)
    schedule = elementwise_schedule(problem, (32, 8), legal_width(st, problem))
    return lower_elementwise(problem, schedule, st)


def test_access_plan(monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    st = _statement()
    st.ins[0].array.align = 8
    plan = _plan(st)
    assert plan.guarded_dims == (1, 0)
    assert plan.access.width == 4
    assert [a.kind for a in plan.access.inputs] == [
        AccessKind.VECTOR,
        AccessKind.VECTOR,
        AccessKind.BROADCAST,
        AccessKind.CONSTANT,
    ]
    assert [a.alignment for a in plan.access.inputs] == [8, 16, None, None]
    assert plan.access.output.alignment == 8
    monkeypatch.setenv("AIC_VEC", "0")
    assert lower_elementwise(plan.problem, plan.schedule, st).access == plan.access
    scalar = _plan(st)
    assert scalar.access.width == 1
    assert scalar.access.output.kind is AccessKind.SCALAR
    assert plan.access.width == 4
    prog = Program([], [], [], [st], [])
    vector_kernel = emit_elementwise(prog, st, 0, plan)
    scalar_kernel = emit_elementwise(prog, st, 1, scalar)
    assert "vector.load" in vector_kernel.text
    assert "vector.load" not in scalar_kernel.text
    assert emit_elementwise(prog, st, 0, plan).text == vector_kernel.text
    assert not hasattr(st, "vec")


@pytest.mark.parametrize("columns,width", [(256, 8), (258, 2), (259, 1)])
def test_tail_policy(monkeypatch, columns, width):
    monkeypatch.setenv("AIC_VEC", "1")
    plan = _plan(_statement(columns))
    assert plan.access.width == width
    assert (1 in plan.guarded_dims) == (columns != 256)


def test_reject_invalid_vector_access(monkeypatch):
    monkeypatch.setenv("AIC_VEC", "1")
    st = _statement()
    st.ins[0].array.strides = [528, 2]
    plan = _plan(st)
    assert plan.access.width == 1
    with pytest.raises(PolyUnsupported, match="alignment or stride"):
        lower_elementwise(plan.problem, ElementwiseSchedule((1, 0), (32, 8, 1), 8), st)


def test_direct_and_auto_reject_dependent_writes():
    from aic.core.codegen.nvgpu.generic.elementwise import gen_elementwise

    st = _statement(256)
    st.out = Operand(Array("out", [9], dtype=bfloat16), dims=[0])
    schedule = ElementwiseSchedule((1, 0), (32, 1, 1), 1)
    with pytest.raises(PolyUnsupported, match="carries a dependence"):
        lower_elementwise(extract_elementwise(st), schedule, st)
    with pytest.raises(PolyUnsupported, match="carries a dependence"):
        gen_elementwise(Program([], [], [], [st], []), st, 0, (32, 8))


def test_elementwise_schedule_snapshots_launch():
    st = _statement(256)
    axes, tiles = [1, 0], [32, 1, 1]
    schedule = ElementwiseSchedule(axes, tiles, 1)
    plan = lower_elementwise(extract_elementwise(st), schedule, st)
    axes.reverse()
    tiles[0] = 16
    spec = emit_elementwise(Program([], [], [], [st], []), st, 0, plan)
    assert plan.schedule.axes == (1, 0)
    assert spec.grid == (8, 9, 1)
    assert spec.block == (32, 1, 1)
    assert spec.grid[0] * spec.block[0] == st.bounds[1]


def test_direct_elementwise_rejects_unrelated_domain():
    st = _statement(256)
    problem = extract_elementwise(_statement(128))
    with pytest.raises(PolyUnsupported, match="domain"):
        lower_elementwise(problem, ElementwiseSchedule((1, 0), (32, 1, 1), 1), st)


@pytest.mark.parametrize("vec", ["0", "1"])
def test_streaming_params_require_one_to_one_access(monkeypatch, vec):
    monkeypatch.setenv("AIC_VEC", vec)
    monkeypatch.setenv("AIC_LD_HINT", "1")
    st = _statement()
    plan = _plan(st)
    # Neither the row nor column broadcast qualifies, even if loaded as a vector.
    assert plan.streaming_params == (0,)
    monkeypatch.setenv("AIC_LD_HINT", "0")
    assert not _plan(st).streaming_params
    assert lower_elementwise(plan.problem, plan.schedule, st).streaming_params == (0,)


@pytest.mark.parametrize("reuse", ["zero", "overlap", "alias", "twice", "tagged"])
def test_reused_or_unproven_operand_stays_cached(monkeypatch, reuse):
    monkeypatch.setenv("AIC_LD_HINT", "1")
    st = _statement()
    x = st.ins[0].array
    if reuse == "zero":
        x.strides = [0, 1]
    elif reuse == "overlap":
        x.strides = [128, 1]
    elif reuse == "alias":
        x.alias_of = Array("root", x.shape, dtype=x.dtype)
    elif reuse == "twice":
        st.ins[1] = st.ins[0]
    else:
        st.tag = "special"
    assert not _plan(st).streaming_params


def test_streaming_excludes_a_buffer_shared_with_another_kernel(monkeypatch):
    monkeypatch.setenv("AIC_LD_HINT", "1")
    st, other = _statement(), _statement()
    plan = _plan(st)

    def lower():
        return lower_elementwise(plan.problem, plan.schedule, st, statements=[st, other])

    assert lower().streaming_params == (0,)
    other.ins[0] = st.ins[0]
    assert not lower().streaming_params
