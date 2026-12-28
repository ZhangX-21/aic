"""Check eligibility for normalization with two compressed slots per page."""

from aic.problems.hca.c128 import NormStoreProblem


def validate_norm_store(p: NormStoreProblem):
    if (type(p.rows) is not int or not 0 <= p.rows <= 65535 or p.ratio != 128
            or type(p.page_bits) is not int or p.page_bits != 1 or not 0 < p.eps <= 1):
        raise ValueError("Expected C128 with two slots per page and positive epsilon")
