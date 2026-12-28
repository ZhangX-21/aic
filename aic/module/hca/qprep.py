"""Single-token HCA query preparation using the Core reduction tree."""
import torch

from .hca_input import bind


class QPrep:
    """Construct before capture. Supply a valid device index into the rotary table."""

    def __init__(self, *, warps=1):
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("QPrep requires SM100")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct QPrep outside capture")
        # Logical input is table[position]. The launcher binds this view on device.
        inputs = (torch.empty((16, 512), device="meta", dtype=torch.bfloat16),
                  torch.empty((1, 64), device="meta", dtype=torch.float32))
        self.launch = bind("hca_qprep", inputs, warps)

    def __call__(self, query, table, position):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong QPrep stream")
        if table.ndim != 2 or not table.shape[0]:
            raise ValueError("expected a nonempty rotary table")
        for tensor, shape, dtype, alignment in (
            (query, (16, 512), torch.bfloat16, 16),
            (table, (table.shape[0], 64), torch.float32, 16),
            (position, (1,), torch.int64, 8),
        ):
            if (tensor.device != self.stream.device or tensor.dtype != dtype
                    or tensor.shape != shape or not tensor.is_contiguous()
                    or tensor.is_neg() or tensor.data_ptr() % alignment):
                raise ValueError("invalid QPrep operand")
        out = torch.empty_like(query)
        self.launch([query, table, position, out])
        return out
