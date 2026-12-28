"""Affine indexing maps for structured operations."""


def dim(position):
    return f"d{position}"


def constant(value):
    return str(value)


def affine_map(num_dims, results):
    """affine_map<(d0, ..., d{num_dims-1}) -> (results)>; results are dim(i) / constant(c) expressions."""
    if type(num_dims) is not int or num_dims < 0:
        raise ValueError("expected a nonnegative affine rank")
    if isinstance(results, str):
        raise TypeError("expected a sequence of affine expressions")
    results = tuple(results)
    for expr in results:
        if not isinstance(expr, str) or not expr.strip():
            raise ValueError("expected a nonempty affine expression")
    dims = ", ".join(dim(i) for i in range(num_dims))
    return f"affine_map<({dims}) -> ({', '.join(results)})>"


def identity_map(rank):
    return affine_map(rank, [dim(i) for i in range(rank)])
