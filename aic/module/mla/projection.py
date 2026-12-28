import torch

from aic.targets.nvgpu.common.contracts import projection_problem
from aic.problems.mla.projection import MLA_SHAPES
from aic.module.projection import _Projection
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.sm100.projection.schedule import supports_projection_rows
from aic.sched.nvgpu.target import supports_sm100_decode


class MlaProjection(_Projection):
    """One prequantized MLA projection. Construct outside graph capture."""

    def __init__(self, rows, role, *, rolled=False):
        if type(role) is not str or role not in MLA_SHAPES:
            raise ValueError("unknown MLA projection")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct MLA projection before capture")
        if type(rows) is not int or rows <= 0:
            raise PolyUnsupported("invalid MLA row count")
        super().__init__(projection_problem(role, rows, *MLA_SHAPES[role]), rolled=rolled)


class _StandaloneMlaProjection(MlaProjection):
    def __call__(self, x, weight, scales, activation_scales, *, out=None):
        return self._run(x, weight, scales, activation_scales, None, out)


class MlaGate(_StandaloneMlaProjection):
    """Standalone low-latency Gate logits with optional caller-owned BF16 output."""

    def __init__(self, rows):
        super().__init__(rows, "gate")


class MlaQkvA(_StandaloneMlaProjection):
    """Replicated MLA projection returning Q latent, KV latent and RoPE in model order."""

    def __init__(self, rows):
        super().__init__(rows, "qkv_a")


class MlaProjectionAdapter:
    """Explicit SGLang projections. None asks the caller to use its model path."""

    def __init__(self):
        self.projections = {}

    def __call__(self, name, layer, x):
        if type(name) is not str or name not in MLA_SHAPES:
            return None
        from sglang.srt.layers.quantization.ernie55_low_latency_gemm import Ernie5_5LowLatencyGemm as G

        plan = getattr(layer, G.PLAN_ATTR, None)
        if (not isinstance(plan, G) or getattr(layer, "bias", None) is not None
                or not isinstance(x, (tuple, list)) or len(x) != 2 or not torch.cuda.is_available()):
            return None
        q, sf = x
        n, k = MLA_SHAPES[name]
        if not isinstance(q, torch.Tensor) or q.ndim != 2 or not supports_projection_rows(q.size(0)):
            return None
        m = q.size(0)
        device = torch.device("cuda", torch.cuda.current_device())
        fp8 = torch.float8_e4m3fn
        bindings = ((q, fp8, (m, k)), (sf, torch.uint8, (m, k // 32)),
                    (getattr(plan, "weight", None), fp8, (n, k)), (getattr(plan, "sfb", None), torch.uint8, (n, k // 32)))
        for tensor, dtype, shape in bindings:
            if (not isinstance(tensor, torch.Tensor) or tensor.device != device or tensor.dtype != dtype
                    or tensor.layout != torch.strided or tensor.is_neg() or tensor.shape != shape
                    or not tensor.is_contiguous() or not tensor.data_ptr() or tensor.data_ptr() % 16):
                return None
        key = (name, m, device, torch.cuda.current_stream())
        if key not in self.projections:
            if torch.cuda.is_current_stream_capturing() or not supports_sm100_decode(torch.cuda.get_device_capability()):
                return None
            try:
                self.projections[key] = MlaProjection(m, name)
            except PolyUnsupported:
                return None
        return self.projections[key](q, plan.weight, plan.sfb, sf)


class MlaTail:
    """Prequantized Q latent and BF16 postmix rows to local BF16 output."""

    def __init__(self, rows):
        from aic.problems.mla.projection import TailGateProblem, TailOutputProblem

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct MLA tail before capture")
        self.gate = _Projection(projection_problem("tail_gate", rows, TailGateProblem.outputs, TailGateProblem.features))
        self.output = _Projection(projection_problem("tail_output", rows, TailOutputProblem.outputs, TailOutputProblem.features))

    def __call__(self, q, sf, postmix, gate_weight, gate_scales, weight, scales):
        m = self.gate.rows
        for t, shape, dtype in ((postmix, (m, 4096), torch.bfloat16),
                                (weight, (4096, 4096), torch.float8_e4m3fn),
                                (scales, (4096, 128), torch.uint8)):
            if (not isinstance(t, torch.Tensor) or t.device != self.output.device or t.dtype != dtype
                    or t.layout != torch.strided or t.shape != shape or not t.is_contiguous()
                    or t.is_neg() or not t.data_ptr() or t.data_ptr() % 16):
                raise ValueError("invalid MLA tail output projection binding")
        gate = self.gate(q, gate_weight, gate_scales, sf)
        return self.output(postmix, weight, scales, gate=gate)
