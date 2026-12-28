"""Count sparse and window tiles and cap the persistent worker budget."""

from aic.problems.mla.core import MlaCoreProblem


def core_schedule(batch, tiles, blocks):
    """All partials must be claimable before any persistent CTA waits for a row."""
    workers = min(blocks, batch * tiles) if blocks else None
    # With full coverage the first 32 CTAs can each reduce two output
    # fragments without a second claim.
    return workers, workers == batch * tiles


def pair_combine_columns(tiles):
    return tiles == 64


def partial_tiles(p: MlaCoreProblem):
    return (p.topk + 63) // 64 + (p.window + 63) // 64


def validate_core_tiles(p: MlaCoreProblem):
    if not 33 <= partial_tiles(p) <= 64:
        raise ValueError("MLA Core requires 33..64 tiles")
