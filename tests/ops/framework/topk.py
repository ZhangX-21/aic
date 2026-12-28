import torch
from torch.library import custom_op

from aic.importer import select as lowering


def _router_shape(logits, topk, scale):
    if scale.dtype != torch.float32:
        raise ValueError("split_topk requires FP32 scale")
    tokens, width = logits.shape
    experts = width // 2
    if width % 2 or tokens < 1 or not 1 <= topk <= experts:
        raise ValueError("split_topk requires nonempty [T, 2E] logits and 1 <= topk <= E")
    return tokens, experts


@custom_op("fixture_fx::split_topk", mutates_args=())
def split_topk(logits: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor, num_token_non_padded: torch.Tensor, topk: int,
               renormalize: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T, E = _router_shape(logits, topk, scale)
    x = torch.sigmoid(logits.float())
    score = x[:, :E] + x[:, E:]
    choice = score + bias
    order = torch.empty_like(choice, dtype=torch.long)
    torch.sort(choice, dim=1, descending=True, stable=True, out=(choice, order))
    ids = order[:, :topk].int()
    w = torch.gather(score, 1, ids)
    if renormalize:
        den = w.sum(1, keepdim=True)
        # All scores are nonnegative. A zero denominator implies a row
        # of zeros. Clamping to the smallest positive FP32 value leaves
        # every nonzero denominator unchanged, including subnormals.
        if w.is_cuda:
            w.div_(den.clamp_min_(2.0**-149))
        else:
            # CPU callers can enable flush-to-zero for subnormal values.
            w.div_(den.masked_fill_(den == 0, 1))
    w = w * torch.gather(scale.expand_as(score), 1, ids)
    if T == 1:
        ids.masked_fill_(num_token_non_padded <= 0, -1)
    else:
        rows = torch.arange(T, dtype=torch.int32, device=logits.device)
        ids.masked_fill_(rows[:, None] >= num_token_non_padded, -1)
    return w, ids, score


@split_topk.register_fake
def _(logits, bias, scale, num_token_non_padded, topk, renormalize):
    T, E = _router_shape(logits, topk, scale)
    return (logits.new_empty((T, topk), dtype=torch.float32), logits.new_empty((T, topk), dtype=torch.int32), logits.new_empty((T, E), dtype=torch.float32))

lowering.SPLIT_TOPK.register(torch.ops.fixture_fx.split_topk.default)
