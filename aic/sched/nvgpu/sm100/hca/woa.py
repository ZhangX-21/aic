"""Select weight and activation prefetch stages for WoA."""


def validate_woa(p):
    if any(type(v) is not int for v in (p.groups, p.n, p.k, p.tokens, p.stride)):
        raise ValueError("integer WoA geometry required")
    if ((p.groups, p.n, p.k) != (2, 1024, 4096) or p.stride not in (4096, 4160)
            or not 1 <= p.tokens <= 16):
        raise ValueError("unsupported WoA geometry")


def woa_schedule(p):
    # Two 128-wide K tiles per stage hide TMA latency without exhausting
    # shared memory. Rotate four scale sets across the two pending stages.
    validate_woa(p)
    return 4, 2, 2, 4, 4
