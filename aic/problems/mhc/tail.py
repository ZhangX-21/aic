"""Four-stream post-mix, optional mean, gated head and final RMS norm."""
from dataclasses import dataclass

from aic.core.dtypes import bfloat16, float32


HC = 4


@dataclass(frozen=True)
class HcTailProblem:
    M: int
    H: int
    aux: bool
    norm_eps: float = 1e-6
    hc_eps: float = 1e-6
    rms_eps: float = 1e-6
    # The original HalOps tail and the SGLang mHC operators have different rounding and RMS conventions.
    mhc: bool = False
    with_post: bool = True


def tail_inputs(m, h):
    """Ordered HALOps tail operands shared by import and runtime validation."""
    return (
        ((m, h), bfloat16), ((m, HC, h), bfloat16),
        ((m, HC), float32), ((m, HC, HC), float32),
        ((HC, HC * h), float32), ((1,), float32), ((HC,), float32),
        ((h,), bfloat16),
    )
