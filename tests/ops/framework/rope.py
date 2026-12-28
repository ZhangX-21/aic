import torch
from torch.library import custom_op

from aic.importer import rope as lowering

from aic.importer.common import reference_fma

_ROPE = 64


_fma = reference_fma


def _rotate(x, freqs, positions, inverse):
    """x [..., 64] bf16 -> rotated pairs, bf16"""
    xr, xi = x[..., 0::2].float(), x[..., 1::2].float()
    f = freqs[positions.long()].view(positions.shape[0], *([1] * (x.dim() - 2)), -1, 2)
    c, s = f[..., 0], f[..., 1]
    if inverse:
        re, im = _fma(xr, c, xi * s), _fma(xi, c, -(xr * s))
    else:
        re, im = _fma(xr, c, -(xi * s)), _fma(xr, s, xi * c)
    return torch.stack([re, im], -1).flatten(-2).bfloat16()


@custom_op("fixture_fx::rope", mutates_args=())
def rope(x: torch.Tensor, freqs: torch.Tensor, positions: torch.Tensor, inverse: bool) -> torch.Tensor:
    return _rotate(x, freqs, positions, inverse)


@rope.register_fake
def _(x, freqs, positions, inverse):
    return x.new_empty(x.shape, dtype=torch.bfloat16)


@custom_op("fixture_fx::q_norm_rope", mutates_args=())
def q_norm_rope(q: torch.Tensor, freqs: torch.Tensor, positions: torch.Tensor, eps: float) -> torch.Tensor:
    T, H, D = q.shape
    x = q.float().view(T, H, 2, 32, 8)                         # [i, lane, j]: element (lane + 32 i) * 8 + j
    acc = torch.zeros(T, H, 32, device=q.device, dtype=torch.float32)
    # Keep the exact lane order and FP32 rounding after each accumulation.
    for block in x.unbind(2):
        for column in block.unbind(-1):
            value = column.double()
            acc = _fma(value, value, acc)
    lane = torch.arange(32, device=q.device)
    for m in (16, 8, 4, 2, 1):
        acc = acc + acc[:, :, lane ^ m]
    norm = torch.rsqrt(acc[:, :, :1] * (1.0 / D) + eps)         # every lane holds the same sum
    y = (q.float() * norm).bfloat16()
    y[..., D - _ROPE:] = _rotate(y[..., D - _ROPE:], freqs, positions, False)
    return y


@q_norm_rope.register_fake
def _(q, freqs, positions, eps):
    return q.new_empty(q.shape, dtype=torch.bfloat16)

lowering.ROPE.register(torch.ops.fixture_fx.rope.default)

lowering.Q_NORM_ROPE.register(torch.ops.fixture_fx.q_norm_rope.default)
