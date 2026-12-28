"""Single-stream MLA BMM projections and gathered attention mixing."""
import torch

from aic.problems.mla.bmm import MlaBmmProblem


class _Projection:
    def __init__(self, nc):
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0):
            raise ValueError("MLA BMM requires SM100")
        self.nc = nc
        self.cache = {}

    def __call__(self, x, weight, out):
        self._launch(x, weight, out, None)

    def _launch(self, x, weight, out, rope):
        launch, tensors = self.bind(x, weight, out, rope)
        launch(tensors)

    def bind(self, x, weight, out, rope=None):
        """Check the actual views and resolve the launcher without writing outputs."""
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong MLA BMM stream")
        spans = []
        for v, alignment in ((x, 4), (weight, 16), (out, 2)):
            if (v.device != self.stream.device or v.dtype != torch.bfloat16 or v.layout != torch.strided
                    or v.ndim != 3 or v.is_neg() or not v.numel() or not v.data_ptr() or v.data_ptr() % alignment):
                raise ValueError("invalid MLA BMM tensor")
            start = v.data_ptr()
            end = start + 2 * (1 + sum((n - 1) * s for n, s in zip(v.shape, v.stride())))
            if v is out and any(start < hi and lo < end for lo, hi in spans):
                raise ValueError("MLA BMM output overlaps input")
            spans.append((start, end))
        t, h, k = x.shape
        p = MlaBmmProblem(t, h, k, weight.size(2), x.stride(1))
        stride = tuple(out.stride())
        if (x.stride() != (h * p.head_stride, p.head_stride, 1)
                or weight.shape != (h, k, p.n) or not weight.is_contiguous()
                or out.shape != (h, t, p.n) or stride[-1] != 1):
            raise ValueError("invalid MLA BMM matrix layout")
        tensors = [x, weight, out]
        name = self.name
        if rope is not None:
            table, positions, start = rope
            if (type(start) is not int or start != k or x.data_ptr() % 16
                    or x.untyped_storage().nbytes() - x.storage_offset() * 2 < t * h * p.head_stride * 2):
                raise ValueError("missing or unaligned KC suffix")
            spans[0] = (x.data_ptr(), x.data_ptr() + t * h * p.head_stride * 2)
            for v, dtype, align in ((table, torch.float32, 16), (positions, torch.int64, 8)):
                if (v.layout != torch.strided or v.device != self.stream.device or v.dtype != dtype
                        or v.is_neg() or not v.is_contiguous() or not v.data_ptr() or v.data_ptr() % align):
                    raise ValueError("invalid rotation metadata")
                spans.append((v.data_ptr(), v.data_ptr() + v.nbytes))
            if table.ndim != 2 or table.size(1) != 64 or not table.size(0) or positions.shape != (t,):
                raise ValueError("invalid rotation dimensions")
            for i, (lo, hi) in enumerate(spans):
                if any(lo < end and begin < hi for begin, end in spans[:i]):
                    raise ValueError("overlapping KC rotation buffers")
            tensors.extend((table, positions))
            name = "mla_bmm_kc_rope"
        aligned_x = x.data_ptr() % 16 == 0
        table_rows = table.size(0) if rope is not None else None
        key = (p, stride, self.nc, aligned_x, table_rows)
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                from .mla_decode import ColdCapture

                raise ColdCapture("warm up MLA BMM before capture")
            self.cache[key] = self._compile(p, stride, name, aligned_x, table_rows)
        return self.cache[key], tensors

    def _compile(self, problem, stride, name, aligned_x, table_rows):
        from aic.core.implementations import implementations
        from aic.targets.nvgpu.linalg import read_linalg
        from aic.targets.nvgpu.sm100.mla import projection  # noqa: F401  register KC and VC
        from aic.importer.mla.bmm import import_projection

        source = import_projection(problem, stride, table_rows=table_rows)
        program = read_linalg(source, fuse_special=True, chip="sm_100a")
        options = dict(table_rows=table_rows) if table_rows is not None else {}
        launcher = implementations.bind(name, backend="nvgpu", route="kernel", exact=True,
                                        program=program, nc=self.nc, aligned_x=aligned_x, **options)
        if launcher is None:
            raise ValueError(f"no implementation for {name}")
        return launcher


class BmmKc(_Projection):
    """Write [16,T,512] in token-major storage. Warm up before graph capture."""

    name = "mla_bmm_kc"

    def __init__(self, nc=64):
        super().__init__(nc)

    def __call__(self, x, weight, out, *, rope=None):
        """Optional (table, positions, 192) rotates the backing query suffix in place."""
        self._launch(x, weight, out, rope)


class BmmVc(_Projection):
    """Write contiguous [16,T,256]. Warm up before graph capture."""

    name = "mla_bmm_vc"

    def __init__(self, nc=32):
        super().__init__(nc)


class PostmixBmm(_Projection):
    """Mix gathered BF16 heads into an independent contiguous [T,16,256] output."""

    def __init__(self, nc=32):
        super().__init__(nc)

    def _rows(self, mix, attention, other, alignment):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong postmix stream")
        for x, align in ((mix, 4), (attention, 16), (other, alignment)):
            if (not isinstance(x, torch.Tensor) or x.device != self.stream.device
                    or x.dtype != torch.bfloat16 or x.layout != torch.strided or x.is_neg()
                    or not x.is_contiguous() or not x.data_ptr() or x.data_ptr() % align):
                raise ValueError("invalid postmix tensor")
        if attention.ndim != 3:
            raise ValueError("expected gathered heads")
        t = attention.size(1)
        if mix.shape != (16, 64) or attention.shape != (64, t, 256):
            raise ValueError("invalid postmix inputs")
        return t

    def gate_quant(self, mix, attention, gate):
        """Fuse gathered Postmix with BF16 sigmoid gating and MXFP8 quantization."""
        from .mla_decode import bind

        t = self._rows(mix, attention, gate, 16)
        if gate.shape != (t, 4096):
            raise ValueError("expected gate logits [T,4096]")
        launch = bind(self.cache, "mla_postmix_gate_quant", (mix, attention, gate), self.nc)
        codes = gate.new_empty((t, 4096), dtype=torch.float8_e4m3fn)
        scales = gate.new_empty((t, 128), dtype=torch.uint8)
        launch([mix, attention, gate, codes, scales])
        return codes, scales

    def __call__(self, mix, attention, out):
        launch, args = self.bind(mix, attention, out)
        launch(args)
        return out

    def bind(self, mix, attention, out):
        t = self._rows(mix, attention, out, 2)
        key = (t, self.nc)
        if out.shape != (t, 16, 256):
            raise ValueError("invalid postmix geometry")
        for x in (mix, attention):
            if x.data_ptr() < out.data_ptr() + out.nbytes and out.data_ptr() < x.data_ptr() + x.nbytes:
                raise ValueError("overlapping postmix output")
        if key not in self.cache:
            if torch.cuda.is_current_stream_capturing():
                from .mla_decode import ColdCapture
                raise ColdCapture("warm up postmix before capture")
            from aic.core.implementations import implementations
            from aic.targets.nvgpu.linalg import read_linalg
            from aic.targets.nvgpu.sm100.mla import projection  # noqa: F401
            from aic.importer.mla.bmm import import_postmix

            program = read_linalg(import_postmix(t), fuse_special=True, chip="sm_100a")
            launcher = implementations.bind("mla_postmix_bmm", backend="nvgpu", route="kernel",
                                            exact=True, program=program, nc=self.nc)
            if launcher is None:
                raise ValueError("no implementation for gathered postmix")
            self.cache[key] = launcher
        return self.cache[key], [mix, attention, out]
