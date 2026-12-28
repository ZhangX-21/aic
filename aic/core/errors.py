"""A candidate may decline before execution without loading a compiler backend."""


class LinalgUnsupported(Exception):
    """The requested representation or implementation cannot handle this program."""


# Callers of either route must catch the same exception.
PolyUnsupported = LinalgUnsupported
