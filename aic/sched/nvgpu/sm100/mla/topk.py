"""Choose cluster sizes and histogram strategies for paged TopK."""

from dataclasses import dataclass

from aic.problems.mla.topk import PagedTopkProblem


@dataclass(frozen=True)
class TopkPolicy:
    splits: tuple
    threads: int = 1024
    compact_rank: bool = False
    threshold: int = 16384
    # Width and whether to use the fine histogram. Near 2*K the
    # cutoff often crosses zero, favoring an unbiased first pass.
    register_paths: tuple = ((3584, True), (4096, False), (8192, True))

    rows: int = 1

    def peer_histogram(self, split, width):
        # Up to four vectors per thread. Keep one private fine histogram
        # per block for the other three blocks to read after cluster sync.
        return split == 4 and (self.full_tiles(split, width) or self.threshold < width <= split * self.threads * 4 * 3)

    def distributed(self, split, width):
        return split == 16 or self.stripe_low_bins(split, width)

    def full_tiles(self, split, width):
        # A single row of four complete, interleaved vectors per thread.
        return self.rows == 1 and split in (4, 8) and width == split * self.threads * 4 * 4

    def stripe_low_bins(self, split, width):
        return self.peer_histogram(split, width) or (split == 8 and (self.rows > 1 or width <= 65536 or self.full_tiles(split, width)))

    def interleave(self, split, width):
        # Keep up to two vectors per thread contiguous. Larger rows
        # distribute successive tiles across the entire cluster.
        return self.stripe_low_bins(split, width) and width > split * self.threads * 4 * 2

    def fine_shift(self, split, width):
        if self.full_tiles(split, width):
            return 11 if split == 4 else 13
        return 14 if split == 8 and self.interleave(split, width) else 15


REGISTER_LIMIT = 24576


def topk_schedule(width, force_cluster, max_split=16):
    # Residency is confirmed by the driver after code generation.
    if not force_cluster and width <= REGISTER_LIMIT:
        return (1,)
    return tuple(n for n in (16, 8, 4) if n <= max_split)


def supports_topk(p: PagedTopkProblem):
    return (all(type(v) is int for v in (p.rows, p.width, p.score_stride, p.table_stride))
            and 0 < p.rows <= 65535 and 0 < p.width <= 131392 and p.width % 4 == 0
            and p.score_stride >= p.width and p.score_stride % 4 == 0 and 0 <= p.table_stride < 2**29)
