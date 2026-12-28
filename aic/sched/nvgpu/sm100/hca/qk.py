"""Select HCA score warp ownership and vector width."""

from aic.problems.hca.qk import QkProblem


def qk_schedule(problem):
    if problem != QkProblem(64, 16, 512):
        raise ValueError("expected a 64 by 16 score tile with head width 512")
    # Four warps read sixteen rows each. A 128-byte atom holds 64 BF16s.
    return 4, 64
