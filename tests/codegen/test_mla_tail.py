import pytest

from aic.problems.mla.projection import TailGateProblem, TailOutputProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.projection.select import projection_schedule


@pytest.mark.parametrize("rows", range(1, 9))
def test_tail(rows):
    gate, output = TailGateProblem(rows), TailOutputProblem(rows)
    assert (gate.outputs, gate.features, gate.quant_in) == (4096, 1024, False)
    assert (output.outputs, output.features, output.quant_in) == (4096, 4096, True)
    for problem in (gate, output):
        schedule = projection_schedule(problem)
        assert (schedule.tile_rows, schedule.split_k) == (32, 4)
        assert schedule.stages == (4 if problem == gate else (3 if rows == 6 else 2))


@pytest.mark.parametrize("problem", [
    TailGateProblem(0), TailOutputProblem(9), TailGateProblem(2, outputs=2048),
    TailOutputProblem(2, features=2048), TailGateProblem(2, quant_in=True),
])
def test_invalid(problem):
    with pytest.raises(PolyUnsupported):
        projection_schedule(problem)


def test_no_launch_if_tail_output_declines(monkeypatch):
    from aic.module.mla import projection

    calls = []

    def build(problem):
        if isinstance(problem, TailOutputProblem):
            raise PolyUnsupported("output")
        return lambda *args: calls.append("gate")

    monkeypatch.setattr(projection, "_Projection", build)
    monkeypatch.setattr(projection.torch.cuda, "is_current_stream_capturing", lambda: False)
    with pytest.raises(PolyUnsupported, match="output"):
        projection.MlaTail(2)
    assert not calls
