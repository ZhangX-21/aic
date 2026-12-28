import torch
from torch.library import custom_op

from aic.importer import quant as lowering

_GROUP = 128
_FP8_MAX = 448.0


def scale_buffer(T, K, device):
    """int32 [T, K / 512] view of a [K / 512, ceil(T / 4) * 4] buffer: the layout of the library's column-major packed UE8M0 scales."""
    aligned = (T + 3) // 4 * 4
    return torch.empty((K // 512, aligned), dtype=torch.int32, device=device).transpose(0, 1)[:T]


@custom_op("fixture_fx::group_quant_ue8m0", mutates_args=())
def group_quant_ue8m0(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, K = x.shape
    G = K // _GROUP
    xf = x.float().view(T, G, _GROUP)
    amax = torch.nan_to_num(xf.abs(), nan=0.0, posinf=float("inf")).amax(-1).clamp_min(1e-10)
    raw = amax * (1.0 / _FP8_MAX)
    u = raw.view(torch.int32)
    exp = ((u >> 23) & 0xFF) + ((u & 0x7FFFFF) != 0).to(torch.int32)
    inv = ((254 - exp) << 23).view(torch.float32)
    y = torch.fmin(xf * inv[..., None], xf.new_full((), _FP8_MAX))
    q = y.clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn).view(T, K)
    b = (exp & 0xFF).to(torch.int64).view(T, K // 512, 4)
    packed = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).to(torch.int32)
    s = scale_buffer(T, K, x.device)
    s.copy_(packed)
    return q, s


@group_quant_ue8m0.register_fake
def _(x):
    T, K = x.shape
    return x.new_empty((T, K), dtype=torch.float8_e4m3fn), scale_buffer(T, K, x.device)


@custom_op("fixture_fx::postmix_quant", mutates_args=())
def postmix_quant(x: torch.Tensor, mix: torch.Tensor, num_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-head mixing followed by group quantization. For x [T, G, D] bf16 viewed as
    [T, nh, hd] (nh = num_heads, hd = D * G / nh), y[t, h, :] = bf16(sum_h' mix[h, h'] * x[t, h', :]) with a float32 accumulation, then the
    per-token-group FP8 quantization with packed UE8M0 scales of `group_quant_ue8m0` over y flattened to [T, G * D]. Returns (q float8 [T, G, D],
    s int32 [T, G, D / 512]: the transposed view of a [G, D / 512, ceil(T / 4) * 4] buffer, strides (1, (D / 512) * ceil(T / 4) * 4, ceil(T / 4) * 4))."""
    T, G, D = x.shape
    y = torch.matmul(mix.float(), x.reshape(T, num_heads, -1).float()).to(torch.bfloat16).reshape(T, G * D)
    q, s = group_quant_ue8m0(y)
    W = D // 512
    return q.view(T, G, D), s.as_strided((T, G, W), (1, W * ((T + 3) // 4 * 4), (T + 3) // 4 * 4))


@postmix_quant.register_fake
def _(x, mix, num_heads):
    T, G, D = x.shape
    A = (T + 3) // 4 * 4
    W = D // 512
    buf = torch.empty((G, W, A), dtype=torch.int32, device=x.device)
    return x.new_empty((T, G, D), dtype=torch.float8_e4m3fn), buf.permute(0, 2, 1)[:, :T, :].transpose(0, 1)


@custom_op("fixture_fx::postmix_rope_quant", mutates_args=())
def postmix_rope_quant(x: torch.Tensor, mix: torch.Tensor, num_heads: int, freqs: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`fixture_fx::postmix_quant` of x whose last 64 columns of every head are first rotated back by the inverse RoPE (`fixture_fx::rope` with inverse = True, freqs [P, 64] float32,
    positions [T]): the unfused model path `fused_rope_inplace(o[..., -64:], inverse=True)` then the postmix and the wo_a quantization (`postmix_rope_quant` of the library)."""
    from .rope import _rotate

    T, G, D = x.shape
    xr = x.reshape(T, num_heads, -1).clone()
    xr[..., -64:] = _rotate(xr[..., -64:], freqs, positions, True)
    return postmix_quant(xr.reshape(T, G, D), mix, num_heads)


@postmix_rope_quant.register_fake
def _(x, mix, num_heads, freqs, positions):
    T, G, D = x.shape
    A = (T + 3) // 4 * 4
    W = D // 512
    buf = torch.empty((G, W, A), dtype=torch.int32, device=x.device)
    return x.new_empty((T, G, D), dtype=torch.float8_e4m3fn), buf.permute(0, 2, 1)[:, :T, :].transpose(0, 1)

lowering.GROUP_QUANT_UE8M0.register(torch.ops.fixture_fx.group_quant_ue8m0.default)

lowering.POSTMIX_QUANT.register(torch.ops.fixture_fx.postmix_quant.default)

lowering.POSTMIX_ROPE_QUANT.register(torch.ops.fixture_fx.postmix_rope_quant.default)
