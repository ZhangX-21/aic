"""Combine the lookup and materializing copies only when all uses are local."""
from aic.fusion.registry import Priority, fuse


@fuse(priority=Priority.COMPUTE, kind="embedding_materialized",
      pattern=("embedding", "embedding_unsqueeze", "embedding_expand", "embedding_clone"))
def fuse_embedding_expand(chain, ctx):
    """Only merge single-result copies. The driver checks all external uses."""
    return all(len(op.results) == 1 for op in chain)
