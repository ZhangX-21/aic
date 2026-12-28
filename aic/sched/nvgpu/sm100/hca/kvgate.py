"""Check KVGate eligibility and select the reference reduction order."""

from aic.problems.hca.kvgate import KvGateProblem


def validate_kvgate(p: KvGateProblem, box=16, warps=1):
    if (any(type(v) is not int for v in (p.t, p.n, p.k, p.stride, box, warps))
            or warps not in (1, 2) or not 1 <= p.t <= 16 // warps or p.n != 1024
            or p.k != 4096 or p.stride >= 2**26 or p.stride < p.k
            or p.stride % 8 or box not in (16, 32)):
        raise ValueError("unsupported kvgate layout or launch geometry")


def split_k(t):
    """Match SM100 cuBLAS accumulation order for this projection."""
    return t <= 8 or t == 16
