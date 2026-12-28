"""FX (core ATen) graph -> MLIR text (linalg on tensors).

Static shapes. Elementwise ops work on float32, bfloat16 and float16 tensors (and read integer tensors) in one graph: every
value carries its own element type (`ImporterEmitter.dt`), the op bodies compute in float32 and round to the result type of the aten op
(torch semantics: one rounding per aten op). Function arguments may be strided views (`strided=True`). RMSNorm accepts float32,
bfloat16 and float16 and accumulates in float32. Standalone matmul, sum, mean, amax and softmax accept float32 only.
MLA decode preserves bf16/fp16 arithmetic per operator. Unsupported cases raise UnsupportedOp for eager fallback.

Layout of the package, by op category (category modules use @lower on exact overloads):
    common.py     dtype tables, the linalg text emitter (ImporterEmitter)
    compute.py    scalar formulas in broadcast regions and reusable reductions
    unary.py      activations, exp / log / sqrt / abs / pow, dtype casts
    binary.py     add, sub, mul, div (tensor or python scalar on the right)
    reduce.py     sum, mean, amax, softmax
    norm.py       LayerNorm, native LayerNorm and RMSNorm
    matmul.py     mm, bmm, addmm
    view.py       t, permute, transpose, slice, split (layout / view ops)
    quant.py      rowwise E4M3 and group_quant_ue8m0 (FP8 per-token-group quantization with packed UE8M0 scales)
    hca/, mla/, mhc/, mlp/    business-specific computations
    gather.py     aten.embedding (rows of a table selected by integer ids)
    select.py     split_topk (the MoE router: scoring, top-k, renormalization)
    rope.py       NeoX rotation, q_norm_rope, rope (per-head RMSNorm and rotary embedding of the DSV4 attention)
    attention.py  shared attention formulas and decode attributes
    transform.py  normalized Hadamard
    fp8.py        scaled FP8 matmul and block scale decoding
    reinplace.py  remove redundant functionalization copies on a candidate graph
    registry.py   defines lower, register and OpSpec; driver.py walks the FX graph
"""

# Populate registry.ATEN before the driver and backend use it.
from . import unary, binary, reduce, matmul, view, quant, gather, rope, select, norm, transform, attention, fp8  # noqa: F401
from .mhc import mix  # noqa: F401
from .mla import decode  # noqa: F401
from .hca import input as hca_input  # noqa: F401
from aic.fusion.attention import match_attention
from .common import UnsupportedOp
from .driver import import_fx

__all__ = ["import_fx", "match_attention", "UnsupportedOp"]
