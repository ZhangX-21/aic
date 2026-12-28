"""Schedule row ownership and dependent launch for MLA normalization."""


def norm_quant_schedule(rows, warps):
    if warps is None:
        warps = 2 if type(rows) is int and rows % 2 == 0 else 1
    # One row benefits from overlapping the next launch with the reduction.
    return warps, rows == 1
