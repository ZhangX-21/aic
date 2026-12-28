"""Backend ABI extraction for standalone operators with mutable Linalg input."""
from functools import wraps

from aic.core.semantics import verify_import
from aic.core.errors import PolyUnsupported


def contract(fn):
    @wraps(fn)
    def check(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
            raise PolyUnsupported(f"invalid {fn.__name__} ABI") from exc
    return check


def arguments(p):
    mapping = {a.ssa: a for a in p.arrays if a.is_arg}
    if len(mapping) != len(p.func_args):
        raise PolyUnsupported("incomplete or duplicate argument binding")
    return tuple(mapping[name] for name, _ in p.func_args)


@contract
def match_situ(prog, problem):
    from aic.importer.mlp.situ_quant import import_situ
    verify_import(prog, import_situ(problem, regions=bool(prog.groups)))
    return problem


@contract
def match_merge(prog, *, direct):
    from aic.importer.attention import import_combine
    partial, maximum, sums, sink, output = arguments(prog)
    tokens, tiles, heads = maximum.shape
    if min(tokens, tiles) <= 0:
        raise PolyUnsupported("empty combination")
    verify_import(prog, import_combine(tokens, tiles, regions=bool(prog.groups), direct=direct))
    return tokens, tiles


def match_combine(prog, ranks, tpr, ratio):
    from aic.problems.hca.combine import HcaCombineProblem
    return HcaCombineProblem(*match_merge(prog, direct=False), ranks, tpr, ratio)


@contract
def match_mhc_ar(prog, problem, scalars):
    from aic.importer.mhc.allreduce import import_mhc_ar
    verify_import(prog, import_mhc_ar(problem, scalars, regions=bool(prog.groups)))
    return problem


@contract
def verify_partial(prog, p, *, core):
    from aic.importer.mla.partial import import_mla_partial
    verify_import(prog, import_mla_partial(p, core=core, regions=bool(prog.groups)))


@contract
def match_bmm(prog, *, table_rows=None):
    from aic.problems.mla.bmm import MlaBmmProblem
    from aic.importer.mla.bmm import import_projection
    args = arguments(prog)
    x, weight = args[:2]
    out = args[2 if table_rows is None else 4]
    t, h, span = x.shape
    _, k, n = weight.shape
    stride = x.strides[1] if x.strides else span
    if min(t, h, k, n) <= 0 or stride < k:
        raise PolyUnsupported("invalid projection layout")
    problem = MlaBmmProblem(t, h, k, n, stride)
    layout = tuple(out.strides or (t*n, n, 1))
    verify_import(prog, import_projection(problem, layout, table_rows=table_rows))
    return problem, layout


@contract
def match_postmix(prog, *, head_major=True):
    from aic.problems.mla.bmm import MlaBmmProblem
    from aic.importer.mla.bmm import import_postmix
    mix, attention, out = arguments(prog)
    tokens, rows, width = out.shape
    if tokens <= 0:
        raise PolyUnsupported("empty postmix")
    verify_import(prog, import_postmix(tokens, head_major=head_major))
    return MlaBmmProblem(rows, tokens, mix.shape[1], width, mix.shape[1])


@contract
def match_projection(prog, role):
    from aic.problems.hca.projection import GateProblem, QUpProblem, WoBProblem
    from aic.problems.mla.projection import MLA_SHAPES, MlaProjectionProblem, TailGateProblem, TailOutputProblem
    from aic.problems.mlp.projection import DownAllReduceProblem, DownProblem, GateUpProblem
    from aic.problems.mla.wk_proj import WkProblem
    from aic.importer.projection import import_projection
    x, weight, *_ = arguments(prog)
    m, k = x.shape
    n, _ = weight.shape
    stride = x.strides[0] if x.strides else k
    fixed = {"hca_qup": QUpProblem, "hca_gate": GateProblem, "hca_wob": WoBProblem,
             "tail_gate": TailGateProblem, "tail_output": TailOutputProblem}
    if role in fixed:
        problem = fixed[role](m)
    elif role in ("gate_up_bf16", "gate_up_fp8"):
        problem = GateUpProblem(m, role.endswith("_bf16"))
    elif role in ("down_fp8", "down_bf16", "local_down_fp8", "local_down_bf16"):
        cls = DownProblem if role.startswith("local_") else DownAllReduceProblem
        problem = cls(m, role.endswith("_bf16"))
    elif role == "wk":
        problem = WkProblem(m, n, k, stride)
    elif role in MLA_SHAPES:
        problem = MlaProjectionProblem(m, role, n, k)
    else:
        raise PolyUnsupported("unknown projection role")
    verify_import(prog, import_projection(role, m, n if role == "wk" else problem.outputs, k if role == "wk" else problem.features,
                                         stride=stride if role == "wk" else None, compute_regions=bool(prog.groups)))
    return problem


def _matrix(shape, stride, dtype):
    import torch
    return torch.empty_strided(shape, (stride, 1), dtype=dtype, device="meta")


@contract
def verify_paged_topk(p, problem, initial, local):
    import torch
    from aic.importer.mla.paged_topk import import_paged_topk
    pages = arguments(p)[2].shape[1]
    n, width = problem.rows, problem.width
    if pages * 64 < width:
        raise PolyUnsupported("short page table")
    specs = (_matrix((n, width), problem.score_stride, torch.float32),
             torch.empty(n, dtype=torch.int32, device="meta"),
             _matrix((n, pages), problem.table_stride, torch.int32))
    verify_import(p, import_paged_topk(specs, initial, local, regions=bool(p.groups)))


@contract
def verify_pmqa(p, problem):
    import torch
    from aic.importer.mla.pmqa import import_pmqa
    args = arguments(p)
    pages, cols = args[1].shape[0], args[4].shape[1]
    n, width = problem.rows, problem.width
    if pages < 1 or cols * 64 < width or problem.out_stride != width:
        raise PolyUnsupported("invalid paged mapping")
    specs = (torch.empty(n, 1, 64, 128, dtype=torch.float8_e4m3fn, device="meta"),
             torch.empty(pages, 64, 1, 132, dtype=torch.uint8, device="meta"),
             torch.empty(n, 64, device="meta", dtype=torch.float32),
             torch.empty(n, device="meta", dtype=torch.int32),
             _matrix((n, cols), problem.table_stride, torch.int32),
             torch.empty(n, width, device="meta", dtype=torch.float32))
    verify_import(p, import_pmqa(specs, regions=bool(p.groups)))


def match_tail(prog, problem):
    from aic.importer.mhc.tail import import_tail
    verify_import(prog, import_tail(problem, regions=bool(prog.groups)))
    return problem


def projection_problem(role, rows, outputs, features, *, stride=None):
    import os

    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer.projection import import_projection

    regions = os.environ.get("AIC_COMPUTE_REGIONS") == "1"
    text = import_projection(role, rows, outputs, features, stride=stride, compute_regions=regions)
    return match_projection(read_linalg(text), role)
