"""Numerical WoA path for HCA MXFP8 inputs."""
import os

import torch

from aic.module.runtime import ColdCapture
from aic.problems.hca.woa import WoAProblem
from aic.sched.nvgpu.sm100.hca.woa import validate_woa


class WoA:
    """One precompiled token count and activation stride per CUDA stream."""

    def __init__(self, tokens, stride=4096, *, weight_capacity=16):
        if type(weight_capacity) is not int or weight_capacity < 1:
            raise ValueError("expected a positive weight map capacity")
        self.weight_capacity = weight_capacity
        problem = WoAProblem(2, 1024, 4096, tokens, stride)
        validate_woa(problem)
        self.stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability() != (10, 0) or torch.cuda.is_current_stream_capturing():
            raise ValueError("build WoA on SM100 before capture")
        from aic.core.implementations import implementations
        from aic.targets.nvgpu.sm100.hca import woa_binding  # noqa: F401
        from aic.importer.hca.woa import import_woa

        regions = os.getenv("AIC_COMPUTE_REGIONS") == "1"
        source = import_woa(problem, regions=regions)
        bound = implementations.bind("hca_woa", backend="nvgpu", route="kernel", exact=True,
                                     source=source, regions=regions)
        if bound is None:
            raise ValueError("no WoA implementation")
        self.plan, self.module, self.launch = bound
        self.problem = self.plan.problem
        self.maps = {}

    def __call__(self, act, asf, weight, wsf):
        if torch.cuda.current_stream() != self.stream:
            raise ValueError("wrong WoA stream")
        p = self.problem
        fp8 = torch.float8_e4m3fn
        for tensor, shape, dtype in ((act, (2, p.tokens, 4096), fp8), (weight, (2, 1024, 4096), fp8),
                                     (asf, (128, 128), torch.uint8), (wsf, (2, 1024, 128), torch.uint8)):
            if (not isinstance(tensor, torch.Tensor) or tensor.device != self.stream.device or tensor.shape != shape or tensor.dtype != dtype
                    or tensor.layout != torch.strided or tensor.is_neg() or not tensor.data_ptr()
                    or tensor.data_ptr() % 16 or (tensor is not act and not tensor.is_contiguous())):
                raise ValueError("expected aligned WoA inputs with packed SfAtom scales")
        if act.stride() != (p.tokens * p.stride, p.stride, 1):
            raise ValueError("wrong activation strides")
        descriptor = self._weight_map(weight)
        out = torch.empty(p.tokens, 2048, dtype=torch.bfloat16, device=act.device)
        self.launch([wsf, act, asf, out], (descriptor,))
        return out

    def _weight_map(self, weight):
        from aic.targets.nvgpu.cuda import encode_tensor_map

        key = weight.data_ptr()
        if key not in self.maps:
            if torch.cuda.is_current_stream_capturing():
                raise ColdCapture("warm up WoA with this weight before capture")
            if len(self.maps) >= self.weight_capacity:
                self.maps.clear()
            self.maps[key] = encode_tensor_map(key, *self.plan.weight_map)
        return self.maps[key]

    def project_postmix(self, groups, scales, weight, weight_scales):
        """Project the first two of eight group-major Postmix groups without repacking."""
        for tensor, shape in ((groups, (8, self.problem.tokens, 4096)),
                              (weight, (2048, 4096)), (weight_scales, (2048, 128))):
            if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                    or tensor.shape != shape or not tensor.is_contiguous()):
                raise ValueError("expected group-major Postmix and flat contiguous HCA weights")
        # The first two groups share a padded SfAtom with the remaining six.
        return self(groups[:2], scales, weight.view(2, 1024, 4096), weight_scales.view(2, 1024, 128))


class WoAGate:
    """Run Gate alongside WoA, then quantize the gated projection inside WoB."""

    def __init__(self, tokens):
        from .projection import Gate, WoB
        from aic.core.errors import PolyUnsupported
        from aic.sched.nvgpu.sm100.projection.schedule import supports_projection_rows

        validate_woa(WoAProblem(2, 1024, 4096, tokens))
        if not supports_projection_rows(tokens):
            raise PolyUnsupported("WoAGate requires one to eight rows")
        self.woa = WoA(tokens)
        self.gate = Gate(tokens)
        self.wob = WoB(tokens)
        self.side = torch.cuda.Stream()

    def project(self, groups, scales, query, query_scales, weight, weight_scales,
                gate_weight, gate_scales):
        """Return the two BF16 inputs to WoB on the construction stream."""
        main = torch.cuda.current_stream()
        if main != self.woa.stream:
            raise ValueError("wrong WoA Gate stream")
        self.side.wait_stream(main)
        try:
            with torch.cuda.stream(self.side):
                gate = self.gate(query, gate_weight, gate_scales, query_scales)
            projection = self.woa.project_postmix(groups, scales, weight, weight_scales)
        finally:
            main.wait_stream(self.side)
        gate.record_stream(main)
        return projection, gate

    def __call__(self, groups, scales, query, query_scales, weight, weight_scales,
                 gate_weight, gate_scales, wob_weight, wob_scales):
        projection, gate = self.project(groups, scales, query, query_scales, weight,
                                        weight_scales, gate_weight, gate_scales)
        return self.wob(projection, wob_weight, wob_scales, gate=gate)
