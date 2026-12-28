"""Fixed-layout MLA chain components. Build on the stream used for capture."""
import torch

from aic.core.implementations import implementations
from aic.problems.mla.kvprep import KvPrepProblem
from aic.targets.nvgpu.common.cache import cache_problem


def _bind(kind, **options):
    launch = implementations.bind(kind, backend="nvgpu", route="kernel", exact=True, **options)
    if launch is None:
        raise ValueError(f"unsupported MLA stage {kind}")
    return launch


class FusionStages:
    """Local decode only. Positions and unique nonzero slot indices are trusted."""

    def __init__(self, tokens):
        from aic.targets.nvgpu.linalg import read_linalg
        from aic.targets.nvgpu.sm100.mla import projection, stages  # noqa: F401
        from aic.importer.mla.bmm import import_postmix

        if type(tokens) is not int or not 1 <= tokens <= 8:
            raise ValueError("invalid decode batch")
        if torch.cuda.get_device_capability() != (10, 0) or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct fusion stages on SM100 before capture")
        self.stream = torch.cuda.current_stream()
        self.tokens = tokens
        self._gate_cache = {}
        spec = KvPrepProblem(tokens, 1600, 1024, 1e-6, 656, False, False)
        self._store = _bind("mla_kvprep", problem=cache_problem("prep", spec))
        self._both = _bind("mla_kvprep_query", problem=cache_problem("prep_query", spec))
        self._rotate = _bind("mla_query_rope", tokens=cache_problem("rotate_pair", tokens))
        source = import_postmix(tokens, head_major=False)
        program = read_linalg(source, fuse_special=True, chip="sm_100a")
        self._mix = _bind("mla_postmix_bmm", program=program, nc=32, head_major=False)

    def _check(self, tensor, shape, dtype, alignment=16):
        if (torch.cuda.current_stream() != self.stream or tensor.device != self.stream.device
                or tensor.layout != torch.strided or tensor.is_neg() or tensor.dtype != dtype
                or tensor.shape != shape or not tensor.is_contiguous() or not tensor.data_ptr()
                or tensor.data_ptr() % alignment):
            raise ValueError("invalid MLA fusion operand or stream")

    def prepare(self, qkv, weight, table, positions, buffer, slots, query=None):
        """Store KV and optionally return a rotated copy of the query suffix."""
        t = self.tokens
        self._check(qkv, (t, 1600), torch.bfloat16, 32)
        self._check(weight, (512,), torch.bfloat16, 32)
        self._check(table, (table.size(0), 64), torch.float32)
        self._check(positions, (t,), torch.int64, 8)
        self._check(buffer, (buffer.size(0), 656), torch.uint8)
        self._check(slots, (t,), torch.int32, 4)
        args = [qkv, weight, table, positions, buffer, slots]
        if query is not None:
            self._check(query, (t, 16, 256), torch.bfloat16)
        lo = buffer.data_ptr()
        for x in (qkv, weight, table, positions, slots, query):
            if x is not None and x.data_ptr() < lo + buffer.numel() and lo < x.data_ptr() + x.nbytes:
                raise ValueError("overlapping KV buffer")
        if query is None:
            self._store(args)
            return None
        rotated = query.new_empty(t, 16, 64)
        self._both([*args, query[..., 192:], rotated])
        return rotated

    def rotate(self, query, latent, table, positions):
        t = self.tokens
        self._check(query, (t, 16, 256), torch.bfloat16)
        self._check(latent, (t, 1600), torch.bfloat16)
        self._check(table, (table.size(0), 64), torch.float32)
        self._check(positions, (t,), torch.int64, 8)
        qr, kr = query.new_empty(t, 16, 64), query.new_empty(t, 1, 64)
        # Physical ABI starts at both suffixes. The public API returns the key first.
        self._rotate([query[..., 192:], latent[:, 1536:], table, positions, qr, kr])
        return kr, qr

    def postmix_gate(self, mix, attention, gate):
        """Return the rounded projection and its gated MXFP8 codes and scales."""
        from .mla_decode import bind

        t = self.tokens
        self._check(mix, (16, 64), torch.bfloat16)
        self._check(attention, (t, 64, 256), torch.bfloat16)
        self._check(gate, (t, 4096), torch.bfloat16)
        launch = bind(self._gate_cache, "mla_mix_outputs", (mix, attention, gate), 32)
        y = gate.new_empty(t, 4096)
        codes = gate.new_empty((t, 4096), dtype=torch.float8_e4m3fn)
        scales = gate.new_empty((t, 128), dtype=torch.uint8)
        launch([mix, attention, gate, y, codes, scales])
        return y, codes, scales

    def postmix(self, mix, attention):
        self._check(mix, (16, 64), torch.bfloat16)
        self._check(attention, (self.tokens, 64, 256), torch.bfloat16)
        output = attention.new_empty(self.tokens, 4096)
        self._mix([mix, attention, output])
        return output
