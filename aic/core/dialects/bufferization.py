"""Buffer boundaries for destination-passing tensor programs."""

from ..ir.builder import Value


def to_tensor(builder, source, result_type):
    """The caller guarantees exclusive access through this restricted view."""
    name, ty = source
    result = builder.create(
        f"bufferization.to_tensor {name} restrict : {ty} to {result_type}", name_hint="i"
    )
    return Value(result, result_type)


def materialize_in_destination(builder, value, destination):
    """The caller guarantees a writable, non-aliasing destination."""
    source, source_type = value
    target, target_type = destination
    builder.create(
        f"bufferization.materialize_in_destination {source} in restrict writable {target} "
        f": ({source_type}, {target_type}) -> ()",
        results=0,
    )
