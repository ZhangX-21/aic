"""Check HC tail tensors before launch."""
from aic.core.dtypes import bfloat16, float32
from aic.problems.mhc.tail import tail_inputs


def valid_tail_inputs(m, h, inputs):
    import torch

    expected = tail_inputs(m, h)
    types = {bfloat16: torch.bfloat16, float32: torch.float32}
    return len(inputs) == len(expected) and all(
        isinstance(t, torch.Tensor) and t.shape == shape and t.dtype == types[dtype]
        and t.is_cuda and t.device == inputs[0].device
        for t, (shape, dtype) in zip(inputs, expected, strict=True)
    )
