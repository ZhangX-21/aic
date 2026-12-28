"""High-level P1–P3 candidates. The implementation owns access and layout checks."""
from .registry import Priority, fuse


@fuse(priority=Priority.COMPUTE, root_kind="contraction")
def contraction(root, ctx):
    return ctx.collect(root)


@fuse(priority=Priority.REDUCTION, root_kind="reduction")
def reduction(root, ctx):
    return ctx.collect(root, upstream=True)


@fuse(priority=Priority.ELEMENTWISE, root_kind="elementwise", kind="elementwise")
def elementwise(root, ctx):
    return ctx.collect(root)
