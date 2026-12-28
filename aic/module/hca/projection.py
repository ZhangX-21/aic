from aic.targets.nvgpu.common.contracts import projection_problem
from aic.problems.hca.projection import GateProblem, QUpProblem, WoBProblem
from aic.module.projection import _Projection


class QUp(_Projection):
    """Standalone HCA Q Up for prequantized MXFP8 activations."""

    def __init__(self, rows):
        super().__init__(projection_problem("hca_qup", rows, QUpProblem.outputs, QUpProblem.features))


class Gate(_Projection):
    """HCA gate projection with sigmoid after BF16 rounding."""

    def __init__(self, rows):
        super().__init__(projection_problem("hca_gate", rows, GateProblem.outputs, GateProblem.features))


class WoB(_Projection):
    """Pass the BF16 sigmoid output of Gate as the gate keyword."""

    def __init__(self, rows):
        super().__init__(projection_problem("hca_wob", rows, WoBProblem.outputs, WoBProblem.features))
