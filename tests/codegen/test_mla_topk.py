import pytest

from aic.problems.mla.topk import PagedTopkProblem
from aic.core.codegen.nvgpu.sm100.mla.topk_lowering import lower_topk, lower_topk_split
from aic.sched.nvgpu.sm100.mla.topk import supports_topk


@pytest.mark.parametrize("width", [4096, 24576, 24580, 40960, 41024, 131392])
def test_split(width):
    p = PagedTopkProblem(6, width, width, width // 64)
    assert supports_topk(p)
    assert lower_topk(p).splits == ((1,) if width <= 24576 else (16, 8, 4))
    assert lower_topk(p, force_cluster=True).splits[-1] == 4


@pytest.mark.parametrize("width", [0, -1, 4097, 131396])
def test_invalid(width):
    p = PagedTopkProblem(1, width, width, 1)
    assert not supports_topk(p)
    with pytest.raises(ValueError):
        lower_topk(p)


@pytest.mark.parametrize("rows,ss,pts", [(0, 4, 1), (65536, 4, 1), (2, 2, 1), (2, 5, 1), (2, 4, -1)])
def test_invalid_layout(rows, ss, pts):
    p = PagedTopkProblem(rows, 4, ss, pts)
    assert not supports_topk(p)
    with pytest.raises(ValueError):
        lower_topk(p)


@pytest.mark.parametrize("cap,expected", [(16, (16, 8, 4)), (8, (8, 4)), (4, (4,))])
@pytest.mark.parametrize("width", [4096, 16384, 16388, 32768, 32772, 33088, 49152, 49156, 65536, 65540, 131068, 131072, 131076, 131392])
@pytest.mark.parametrize("rows", [1, 2, 6])
def test_cluster_cap(cap, expected, width, rows):
    p = PagedTopkProblem(rows, width, width, (width + 63) // 64)
    plan = lower_topk_split(p, cap)
    assert plan.splits == expected
    for split in plan.splits:
        cluster = plan.cluster(split)
        assert cluster is plan.cluster(split)
        standard = lower_topk(p, force_cluster=True).cluster(split)
        assert cluster.compact_rank and not standard.compact_rank
        four = split == 4 and rows == 1 and width == 65536
        peer = four or (split == 4 and 16384 < width <= 49152)
        assert cluster.peer_histogram == peer
        assert standard.peer_histogram == peer
        full = four or (rows == 1 and split == 8 and width == 131072)
        assert cluster.full_tiles == full
        striped = peer or full or (split == 8 and (rows > 1 or width <= 65536))
        assert cluster.stripe == striped
        assert cluster.distributed == (split == 16 or striped)
        wide_eight = split == 8 and striped and width > 65536
        assert cluster.interleave == (wide_eight or (peer and width > 32768))
        assert cluster.fine_shift == (11 if four else 13 if full else 14 if wide_eight else 15)
    assert plan.block == (1024, 1, 1)


@pytest.mark.parametrize("cap", [1, 2, 6, 32, 4.0, True])
def test_invalid_cap(cap):
    with pytest.raises(ValueError):
        lower_topk_split(PagedTopkProblem(1, 4096, 4096, 64), cap)


def test_replay_switch_and_buffer_schedule():
    p = PagedTopkProblem(6, 33088, 33088, 0)
    for plan in (lower_topk(p), lower_topk_split(p)):
        assert plan.cluster(16).threshold == 16384
        assert plan.grid(6, 16) == (16, 6, 1)
        with pytest.raises(ValueError):
            plan.grid(6, 1)


@pytest.mark.parametrize("regions", [False, True])
@pytest.mark.parametrize("n,w,initial,local", [(1, 4, 0, 0), (1, 4096, 4, 64), (6, 131392, 0, 0),
                                              (2, 2048, 0, 1), (8, 32768, 64, 0)])
def test_paged_graph(regions, n, w, initial, local):
    import torch
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.targets.nvgpu.common.contracts import verify_paged_topk
    from aic.importer.mla.paged_topk import import_paged_topk
    from aic.core.errors import PolyUnsupported

    scores = torch.empty(n, w + 4)[:, :w]
    pages = torch.empty(1, (w + 63) // 64, dtype=torch.int32).expand(n, -1)
    inputs = scores, torch.empty(n, dtype=torch.int32), pages
    p = PagedTopkProblem(n, w, scores.stride(0), pages.stride(0))
    prog = read_linalg(import_paged_topk(inputs, initial, local, regions=regions))
    verify_paged_topk(prog, p, initial, local)
    with pytest.raises(PolyUnsupported):
        verify_paged_topk(prog, p, initial + 1, local)
    for j, attr, bad in [(0, "bitcast_types", {}), (0, "nondefault_arith", {"bad"}),
                         (2, "integer_predicates", {}), (2, "index_axes", {}),
                         (4, "captures", ()), (4, "yield_name", "wrong")]:
        st = prog.stmts[j]
        old = getattr(st, attr)
        setattr(st, attr, bad)
        with pytest.raises(PolyUnsupported):
            verify_paged_topk(prog, p, initial, local)
        setattr(st, attr, old)
    prog.stmts.append(prog.stmts[0])
    with pytest.raises(PolyUnsupported):
        verify_paged_topk(prog, p, initial, local)


@pytest.mark.parametrize("width,split", [(4096, 1), (32768, 4), (32768, 8), (32768, 16)])
def test_paged_selection_counts_and_ties(width, split):
    import torch
    from aic.module.mla.paged_topk import TopkPaged, TopkSplit

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires SM100")
    op = TopkPaged() if split == 1 else TopkSplit(max_split=split)
    pages = torch.arange(width // 64, dtype=torch.int32, device="cuda").repeat(2, 1)
    lengths = torch.tensor([2049, width], dtype=torch.int32, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(100 + split)
    scores = torch.randn(2, width, generator=generator, device="cuda")
    for x in (scores, scores.round(), torch.ones_like(scores)):
        indices = op(x, lengths, pages)
        for row, length in enumerate((2049, width)):
            selected = indices[row].long()
            assert selected.unique().numel() == 2048
            assert ((selected >= 0) & (selected < length)).all()
            expected = x[row, :length].topk(2048).values
            assert torch.equal(x[row, selected].sort(descending=True).values, expected)
