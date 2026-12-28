import torch
from torch.library import custom_op

from aic.importer import fp8 as lowering


@custom_op("fixture_fx::fp8_block_gemm", mutates_args=())
def fp8_block_gemm(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    return block_product(a, b, scale_a, scale_b)


def block_product(a, b, scale_a, scale_b):
    M, K = a.shape
    N = b.shape[0]
    fa = a.float().view(M, K // 128, 128) * torch.exp2(scale_a.float() - 127)[:, :, None]
    fb = b.float().view(N // 128, 128, K // 128, 128) * torch.exp2(scale_b.float() - 127)[:, None, :, None]
    return (fa.view(M, K) @ fb.view(N, K).T).to(torch.bfloat16)


@fp8_block_gemm.register_fake
def _(a, b, scale_a, scale_b):
    return a.new_empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16)

lowering.BLOCK_GEMM.register(torch.ops.fixture_fx.fp8_block_gemm.default)
