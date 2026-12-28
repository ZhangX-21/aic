import torch
from torch.library import custom_op

from aic.importer.mhc import mix as lowering


@custom_op("fixture_fx::mhc_post", mutates_args=())
def mhc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    n, hc, h = residual.shape
    r, d = residual.double(), x.double()
    out = torch.empty((n, hc, h), dtype=torch.bfloat16, device=x.device)
    f32 = lambda t: t.float().double()
    for o in range(hc):
        p = post[:, o, 0:1].double()
        acc = f32(f32(comb[:, 0, o:o + 1].double() * r[:, 0, :]) + p * d)
        for i in range(1, hc):
            acc = f32(acc + comb[:, i, o:o + 1].double() * r[:, i, :])
        out[:, o, :] = acc.float().to(torch.bfloat16)
    return out


@mhc_post.register_fake
def _(x, residual, post, comb):
    return residual.new_empty(residual.shape, dtype=torch.bfloat16)


# ---------------------------------------------------------------------------------------------------------------------- mhc_pre
_LOG2E = 1.4426950408889634


def _big_fuse_ref(gm, gs, scale, base, res, nw, rms_eps, pre_eps, sink_eps, post_mult, repeat, norm_eps, fleet):
    """torch implementation of the big-fuse step of mhc_pre (the part after the GEMM that produces gm and gs), float32 as the library kernel."""
    n, hc, h = res.shape
    S = gm.shape[0]
    rms = torch.zeros(n, device=res.device, dtype=torch.float32)
    mixes = torch.zeros(n, hc * 6, device=res.device, dtype=torch.float32)
    for s in range(S):
        rms = rms + gs[s]
        mixes = mixes + gm[s, :, :hc * 6]
    rmsv = 1.0 / (torch.sqrt(rms / (hc * h)) + rms_eps) if fleet else torch.rsqrt(rms / (hc * h) + rms_eps)
    mixes = mixes * rmsv[:, None]
    post = torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc]) * post_mult
    cm = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(n, hc, hc)
    rmax = cm.amax(2, keepdim=True)
    cm = torch.exp2((cm - rmax) * _LOG2E) if fleet else torch.exp(cm - rmax)
    cm = cm / cm.sum(2, keepdim=True) + sink_eps
    cm = cm / (cm.sum(1, keepdim=True) + sink_eps)
    for _ in range(repeat - 1):
        cm = cm / (cm.sum(2, keepdim=True) + sink_eps)
        cm = cm / (cm.sum(1, keepdim=True) + sink_eps)
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + pre_eps
    ol = torch.zeros(n, h, device=res.device, dtype=torch.float32)
    for i in range(hc):
        ol = ol + pre[:, i:i + 1] * res[:, i].float()
    olb = ol.bfloat16()
    rn = torch.rsqrt((olb.float() * olb.float()).sum(1) / h + norm_eps)
    return post, cm.reshape(n, hc * hc), (olb.float() * rn[:, None] * nw.float()[None]).bfloat16()


@custom_op("fixture_fx::mhc_pre_big_fuse", mutates_args=())
def mhc_pre_big_fuse(gemm_out_mul: torch.Tensor, gemm_out_sqrsum: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor,
                     residual: torch.Tensor, norm_weight: torch.Tensor, rms_eps: float, hc_pre_eps: float, hc_sinkhorn_eps: float,
                     hc_post_mult_value: float, sinkhorn_repeat: int, norm_eps: float,
                     mhc_align_fleet: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _big_fuse_ref(gemm_out_mul, gemm_out_sqrsum, hc_scale, hc_base, residual, norm_weight, rms_eps, hc_pre_eps, hc_sinkhorn_eps,
                         hc_post_mult_value, sinkhorn_repeat, norm_eps, mhc_align_fleet)


@mhc_pre_big_fuse.register_fake
def _(gemm_out_mul, gemm_out_sqrsum, hc_scale, hc_base, residual, norm_weight, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value,
      sinkhorn_repeat, norm_eps, mhc_align_fleet):
    n, hc, h = residual.shape
    return (residual.new_empty((n, hc), dtype=torch.float32), residual.new_empty((n, hc * hc), dtype=torch.float32),
            residual.new_empty((n, h), dtype=torch.bfloat16))


def _hc_head_ref(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps):
    """Float32 PyTorch reference for the fused head projection."""
    shape, dtype = x.size(), x.dtype
    xf = x.flatten(1).float()
    rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
    mixes = (xf @ hc_fn.t()) * rs
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    return torch.sum(pre.unsqueeze(-1) * xf.view(shape), dim=1).to(dtype)


@custom_op("fixture_fx::mhc_head", mutates_args=())
def mhc_head(x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm_eps: float, hc_eps: float) -> torch.Tensor:
    """y[t, d] = bf16(sum_m pre[t, m] * x[t, m, d]), pre = sigmoid((x . hc_fn^T) * rsqrt(mean(x^2) + norm_eps) * scale + base) + hc_eps; x [T, hc, h]
    bf16, hc_fn [hc, hc * h] float32, hc_scale [1], hc_base [hc] float32; the LM-head mixer of the hidden streams (`fused_hc_head`)."""
    return _hc_head_ref(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps)


@mhc_head.register_fake
def _(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps):
    return x.new_empty((x.shape[0], x.shape[2]))

lowering.MHC_POST.register(torch.ops.fixture_fx.mhc_post.default)

lowering.MHC_PRE_BIG_FUSE.register(torch.ops.fixture_fx.mhc_pre_big_fuse.default)

lowering.MHC_HEAD.register(torch.ops.fixture_fx.mhc_head.default)
