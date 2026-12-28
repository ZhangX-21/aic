"""Distribute MLA cache scatter and quantization over row groups."""


def schedule_store(tokens, scatter_only, *, loc64):
    if scatter_only:
        return 1, 32 if loc64 else 656 // 4
    # A single row exposes four independent quantization groups. Larger
    # batches already distribute across SMs, so keep their groups together.
    return (4, 32) if tokens == 1 else (1, 128)
