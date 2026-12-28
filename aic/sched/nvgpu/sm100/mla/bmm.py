"""Choose decode batch coverage and activation reuse for MLA projections."""


def supports_bmm_rows(tokens):
    return type(tokens) is int and 1 <= tokens <= 8


def vc_direct_input(tokens, nc):
    """Stage long batches once when four warps reuse each row."""
    return nc == 64 and tokens >= 6
