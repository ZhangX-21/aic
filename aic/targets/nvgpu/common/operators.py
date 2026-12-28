"""Whole-call ABI adapters. A tag only proposes parameters for independent replay."""
from dataclasses import dataclass
from itertools import permutations, product

import torch

from aic.core.codegen.nvgpu.generic.operands import EmbeddingMatch, GroupQuantMatch, RopeMatch
from aic.core.dtypes import bfloat16, float8_e4m3fn, float32, int8
from aic.problems.embedding import EmbeddingProblem
from aic.problems.group_quant import GroupQuantProblem
from aic.problems.postmix import PostmixProblem
from aic.problems.rope import RopeProblem
from aic.core.semantics import current_selection, selected_call, verify_import, verify_program
from aic.importer.common import UnsupportedOp
from aic.importer.replay import call_source
from aic.core.linalg import Array
from aic.core.errors import PolyUnsupported

from .contracts import arguments, contract


def _tags(p, prefix):
    return [s.tag for s in p.stmts if (getattr(s, "tag", None) or "").startswith(prefix)]


def _prove(p, kind, operands, results=1, order=(), output_order=()):
    from aic.targets.nvgpu.linalg import TORCH_DTYPE

    args = arguments(p)
    if len(args) != operands.count(None) + results:
        raise PolyUnsupported("unexpected operator argument count")
    if not order and not output_order and current_selection(p, call=(kind, operands, results)):
        return args
    specs = tuple((tuple(a.shape), tuple(a.strides or ()), torch.uint8 if a.dtype == int8 else TORCH_DTYPE[a.dtype])
                  for a in args[:-results])
    try:
        text = call_source(kind, specs, operands, results, bool(p.groups), order, output_order)
        try:
            verify_import(p, text)
        except PolyUnsupported:
            # Direct extract() callers retain singleton-axis indices folded by the pass.
            verify_import(p, text, generalize=False)
    except (UnsupportedOp, OverflowError, RuntimeError) as error:
        raise PolyUnsupported(f"invalid {kind} operands") from error
    return args


@contract
def match_group_quant(p):
    if _tags(p, "gquant:"):
        x, q, s = _prove(p, "group_quant_ue8m0", (None,), 2)
        return GroupQuantMatch(GroupQuantProblem(*x.shape), x, q, s)


@contract
def match_rope(p):
    tags = _tags(p, ("rope:", "qnr:"))
    if not tags:
        return None
    tag, = tags
    eps = float(tag.partition(":")[2]) if tag.startswith("qnr:") else None
    inverse = tag == "rope:1"
    kind = "q_norm_rope" if eps is not None else "rope"
    x, freq, pos, out = _prove(p, kind, (None, None, None, eps if eps is not None else inverse))
    problem = RopeProblem(*x.shape[:2], pos.dtype, inverse=inverse, norm_eps=eps)
    return RopeMatch(problem, x, freq, pos, out)


@dataclass(frozen=True)
class PostmixMatch:
    problem: PostmixProblem
    arrays: tuple[Array, ...]


@contract
def _postmix(p, rotary):
    if not _tags(p, "pmrquant:" if rotary else "pmquant:"):
        return None
    if any(any(v.off or ()) or getattr(v.array, "view", None) for st in p.stmts for v in (*st.ins, st.out)):
        raise PolyUnsupported("postmix requires unsliced inputs and outputs")
    heads = arguments(p)[1].shape[0]
    kind = "postmix_rope_quant" if rotary else "postmix_quant"
    params = (None, None, heads) + ((None, None) if rotary else ())
    x, mix, *rotation, q, s = _prove(p, kind, params, 2)
    problem = PostmixProblem(*x.shape, heads, rotation[-1].dtype if rotary else None)
    return PostmixMatch(problem, (x, mix, q, s, *rotation))


def match_postmix_quant(p):
    return _postmix(p, False)


def match_postmix_rope_quant(p):
    return _postmix(p, True)


@contract
def match_split_topk(p):
    if _tags(p, "topk:"):
        k = arguments(p)[-2].shape[1]
        normalize = bool(_tags(p, "topk:normalize"))
        arrays = _prove(p, "split_topk", (None,) * 4 + (k, normalize), 3)
        return {"arrays": list(arrays), "k": k, "renorm": normalize}


def _mix_abi(p, kind, params=()):
    # Match tensor roles by ABI, without consulting temporary names or instruction positions.
    signatures = {
        "mhc_post": ((bfloat16, 2), (bfloat16, 3), (float32, 3, 1), (float32, 3)),
        "mhc_head": ((bfloat16, 3), (float32, 2), (float32, 1, 1), (float32, 1, 4)),
        "mhc_pre_big_fuse": ((float32, 3), (float32, 2), (float32, 1, 3), (float32, 1, 24),
                             (bfloat16, 3), (bfloat16, 1)),
    }
    roles = signatures[kind]
    results = 3 if kind == "mhc_pre_big_fuse" else 1
    args = arguments(p)
    if len(args) != len(roles) + results:
        raise PolyUnsupported("invalid mix arity")
    choices = [[i for i, a in enumerate(args[:-results])
                if (a.dtype, len(a.shape), a.shape[-1])[:len(role)] == role] for role in roles]
    for order in product(*choices):
        if len(set(order)) != len(roles):
            continue
        binding = () if order == tuple(range(len(roles))) else order
        # Each result must be materialized exactly once. Recover kernel order
        # only after the importer proves the entire caller permutation.
        outputs = args[-results:]
        for permutation in permutations(range(results)):
            canonical = tuple(outputs[permutation.index(i)] for i in range(results))
            reorder = () if permutation == tuple(range(results)) else permutation
            try:
                _prove(p, kind, (None,) * len(roles) + params, results, binding, reorder)
            except PolyUnsupported:
                continue
            return tuple(args[i] for i in order) + canonical
    raise PolyUnsupported("inconsistent mix operands")


@contract
def match_mhc_post(p):
    if _tags(p, "mhcpost:"):
        return _mix_abi(p, "mhc_post")


def _mix(p, kind, tag, names):
    cfg = {}
    for item in tag.split(","):
        key, value = item.split("=")
        cfg[key] = int(value) if key in ("repeat", "fleet") else float(value)
    if cfg.get("fleet", 0) not in (0, 1):
        raise PolyUnsupported("invalid fleet mode")
    params = tuple(bool(cfg[k]) if k == "fleet" else cfg[k] for k in names)
    arrays = _mix_abi(p, kind, params)
    return {"arrays": list(arrays), "cfg": cfg}


@contract
def match_mhc_pre(p):
    if _tags(p, "mhcpre:"):
        tag, = _tags(p, "mhcpre:rms:")
        names = ("rms_eps", "pre_eps", "sink_eps", "post_mult", "repeat", "norm_eps", "fleet")
        return _mix(p, "mhc_pre_big_fuse", tag.removeprefix("mhcpre:rms:"), names)


@contract
def match_hc_head(p):
    if _tags(p, "hchead:"):
        tag, = _tags(p, "hchead:norm_eps=")
        return _mix(p, "mhc_head", tag.removeprefix("hchead:"), ("norm_eps", "hc_eps"))


@contract
def match_fp8_gemm(p):
    tag, = _tags(p, "fp8gemm:scale-")
    mode = tag.split(":")[1].removeprefix("scale-")
    arrays = arguments(p)
    if len(arrays) != 5 or arrays[-1].strides is not None:
        raise PolyUnsupported("FP8 requires four inputs and one dense output")
    if mode == "block":
        _prove(p, "fp8_block_gemm", (None,) * 4)
        a, b, sa, sb = range(4)
    elif (call := selected_call(p)) and call[0] == "_scaled_mm":
        a, b, sa, sb = call[1]
    else:
        # Standalone IR has no FX operand order. Require an exact replay.
        matrices = [i for i, x in enumerate(arrays[:-1]) if x.dtype == float8_e4m3fn]
        scales = [i for i in range(4) if i not in matrices]
        if len(matrices) != 2:
            raise PolyUnsupported("FP8 requires two matrices and two scales")
        for (a, b), (sa, sb) in product(permutations(matrices), permutations(scales)):
            try:
                _prove(p, "_scaled_mm", (None,) * 4, order=(a, b, sa, sb))
                break
            except PolyUnsupported:
                continue
        else:
            raise PolyUnsupported("inconsistent FP8 operands")
    m, k = arrays[a].shape
    return dict(a=a, b=b, sa=sa, sb=sb, out=4, M=m, N=arrays[b].shape[0], K=k, scales=mode)


@contract
def match_embedding(p):
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.importer.replay import embedding_source

    if not _tags(p, "embed:0"):
        return None
    a, b, out = arguments(p)
    index = int(len(b.shape) == 2)
    ids, table = (a, b) if index else (b, a)
    rows, columns = table.shape
    tokens, = ids.shape
    copies = out.shape[1] if len(out.shape) == 3 else 0
    inputs = []
    for x in (a, b):
        dtype = torch.bfloat16 if x is table else torch.int64
        inputs.append(torch.empty_strided(x.shape, x.strides, device="meta", dtype=dtype) if x.strides
                      else torch.empty(x.shape, device="meta", dtype=dtype))
    text = embedding_source(inputs, index, copies, bool(p.groups))
    if p.groups and copies:
        if len(p.groups) != 1 or p.groups[0].kind != "embedding_materialized":
            raise PolyUnsupported("unselected embedding consumers")
        verify_program(p, read_linalg(text, fuse_special=True))
    else:
        verify_import(p, text)
    return EmbeddingMatch(EmbeddingProblem(rows, tokens, columns, copies, ids.dtype, table.dtype), (ids, table, out))
