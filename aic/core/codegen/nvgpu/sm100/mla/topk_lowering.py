"""Physical plans and validation for SM100 paged TopK."""

from dataclasses import dataclass

from aic.problems.mla.topk import PagedTopkProblem
from aic.sched.nvgpu.sm100.mla.topk import REGISTER_LIMIT, TopkPolicy, supports_topk, topk_schedule


# The register and cluster paths share the row histogram and tie storage.
NT = 1024
K = 2048
NBIN = 4096
SCR_OFF = NBIN * 4
SEL_OFF = SCR_OFF + 512
TIE = 4096
TIE_OFF = SEL_OFF + K * 4
R2_OFF = TIE_OFF + TIE * 8
SMEM_SEL = R2_OFF + 2 * NT * 4
REMOTE = SMEM_SEL
ROW_COUNT = REMOTE + TIE * 8
DSM_BYTES = ROW_COUNT + 16
G_NS = NBIN
G_NT = NBIN + 1
G_TIE = NBIN + 8
G_H2 = G_TIE + 2 * TIE
G_H3 = G_H2 + NBIN


def cluster_storage(distributed, peer_histogram):
    """Return shared bytes per CTA and global scratch words per row."""
    if peer_histogram and not distributed:
        raise ValueError("peer histogram requires distributed storage")
    if distributed:
        return DSM_BYTES + (NT * 4 if peer_histogram else 0), NBIN * 4
    return SMEM_SEL, G_H3 + NBIN


@dataclass(frozen=True)
class TopkCluster:
    grid: tuple[int, int, int]
    smem: int
    words: int
    distributed: bool
    peer_histogram: bool
    fine_shift: int
    full_tiles: bool
    stripe: bool
    interleave: bool
    threshold: int
    paths: tuple
    compact_rank: bool

    @property
    def options(self):
        return dict(SPLIT=self.grid[0], DSM=self.distributed, PEER_HIST=self.peer_histogram,
                    FINE_SHIFT=self.fine_shift, FULL_TILES=self.full_tiles, STRIPE=self.stripe,
                    INTERLEAVE=self.interleave, V2MAX=self.threshold, PATHS=self.paths, COMPACT_RANK=self.compact_rank)


@dataclass(frozen=True)
class PagedTopkPlan:
    """All legal launches in preference order, ready for device residency checks."""

    rows: int
    block: tuple[int, int, int]
    clusters: tuple[TopkCluster, ...]

    @classmethod
    def _bind(cls, policy: TopkPolicy, width):
        clusters = []
        for split in policy.splits:
            if split == 1:
                continue
            distributed = policy.distributed(split, width)
            peer = policy.peer_histogram(split, width)
            smem, words = cluster_storage(distributed, peer)
            clusters.append(TopkCluster(
                (split, policy.rows, 1), smem, words, distributed, peer, policy.fine_shift(split, width),
                policy.full_tiles(split, width), policy.stripe_low_bins(split, width),
                policy.interleave(split, width), policy.threshold if distributed else REGISTER_LIMIT,
                policy.register_paths if distributed else (), policy.compact_rank,
            ))
        return cls(policy.rows, (policy.threads, 1, 1), tuple(clusters))

    @property
    def splits(self):
        return tuple(c.grid[0] for c in self.clusters) or (1,)

    def cluster(self, split):
        if type(split) is int:
            for cluster in self.clusters:
                if cluster.grid[0] == split:
                    return cluster
        raise ValueError("unscheduled cluster size")

    def grid(self, rows, split):
        if type(rows) is not int or rows != self.rows:
            raise ValueError("TopK grid must match the scheduled rows")
        if not self.clusters and type(split) is int and split == 1:
            return (rows, 1, 1)
        return self.cluster(split).grid


def lower_topk(p: PagedTopkProblem, force_cluster=False):
    if not supports_topk(p) or type(force_cluster) is not bool:
        raise ValueError("invalid paged TopK geometry")
    return PagedTopkPlan._bind(TopkPolicy(topk_schedule(p.width, force_cluster), rows=p.rows), p.width)


def lower_topk_split(p, max_split=16):
    """Force the cluster path and cap the number of CTAs per row."""
    if not supports_topk(p):
        raise ValueError("invalid paged TopK geometry")
    if type(max_split) is not int or max_split not in (4, 8, 16):
        raise ValueError("expected 4, 8 or 16 CTAs")
    policy = TopkPolicy(topk_schedule(p.width, True, max_split), compact_rank=True, rows=p.rows)
    return PagedTopkPlan._bind(policy, p.width)
