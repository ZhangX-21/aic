"""Define the K indexer decode envelope and default warp count."""

from aic.problems.mla.indexer_k import IndexerKProblem

DEFAULT_WARPS = 4


def supports_indexer_k(p: IndexerKProblem):
    """Static envelope of the current one-warp-per-row decode implementation."""
    return (type(p.tokens) is int and 1 <= p.tokens <= 8
            and type(p.stride) is int and p.stride >= 128 and p.stride % 4 == 0
            and (p.page is None or type(p.page) is int and p.page in (32, 64, 128))
            and type(p.eps) is float and 1e-38 <= p.eps <= 1.0)
