"""Shared SM100 projection binding, validation and launch."""

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.sm100 import down
from aic.problems.projection import OutputProjection
from aic.problems.mla.projection import MlaProjectionProblem
from aic.core.errors import PolyUnsupported
from aic.sched.nvgpu.target import supports_sm100_decode


class _Projection:
    def __init__(self, problem, workspace=None, *, rolled=False):
        self.workspace = workspace
        self.device = torch.device("cuda", torch.cuda.current_device())
        if not supports_sm100_decode(torch.cuda.get_device_capability(self.device)):
            raise ValueError("Projection requires SM100")
        self.rows = problem.rows
        self.quant_in = problem.quant_in
        if workspace is None and isinstance(problem, MlaProjectionProblem):
            bound = implementations.bind("mla_projection", backend="nvgpu", route="kernel", exact=True,
                                         problem=problem, rolled=rolled)
            if bound is None:
                raise PolyUnsupported("unsupported MLA projection")
        elif workspace is None:
            bound = implementations.bind("local_projection", backend="nvgpu", route="kernel", exact=True,
                                         problem=problem, rolled=rolled)
            if bound is None:
                raise PolyUnsupported("unsupported local projection")
        else:
            bound = implementations.bind("down_allreduce", backend="nvgpu", route="kernel", exact=True,
                                         problem=problem, targets=workspace.targets, local=workspace.local)
            if bound is None:
                raise PolyUnsupported("unsupported Down all-reduce")
        self.plan, self.module, self.launch = bound
        self.maps = {}

    def __call__(self, x, weight, scales, activation_scales=None, *, gate=None):
        return self._run(x, weight, scales, activation_scales, gate, None)

    def _run(self, x, weight, scales, activation_scales, gate, out):
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("Projection must run on the device that compiled the plan")
        n, k = self.plan.problem.outputs, self.plan.problem.features
        fp8 = torch.float8_e4m3fn
        inputs = [(x, (self.rows, k), torch.bfloat16 if self.quant_in else fp8),
                  (weight, (n, k), fp8), (scales, (n, k // 32), torch.uint8)]
        if not self.quant_in:
            inputs.append((activation_scales, (self.rows, k // 32), torch.uint8))
        elif activation_scales is not None:
            raise ValueError("BF16 input is quantized internally")
        if isinstance(self.plan.problem, OutputProjection):
            inputs.append((gate, (self.rows, k), torch.bfloat16))
        elif gate is not None:
            raise ValueError("Only WoB accepts a gate")
        buffers = inputs if out is None else inputs + [(out, (self.rows, n), torch.bfloat16)]
        for tensor, shape, dtype in buffers:
            if (not isinstance(tensor, torch.Tensor) or tensor.device != self.device or tensor.shape != shape
                    or tensor.dtype != dtype or tensor.layout != torch.strided or not tensor.is_contiguous()
                    or tensor.is_neg() or not tensor.data_ptr() or tensor.data_ptr() % 16):
                raise ValueError(f"expected contiguous 16-byte aligned {dtype} {shape} on {self.device}")
            if self.workspace:
                start = tensor.data_ptr()
                if any(start < hi and lo < start + tensor.nbytes for lo, hi in self.workspace.reserved):
                    raise ValueError("Projection overlaps communication storage")
        if out is None:
            output = torch.empty(self.rows, n, device=x.device, dtype=torch.bfloat16)
        else:
            start = out.data_ptr()
            if out.requires_grad or any(start < src.data_ptr() + src.nbytes and src.data_ptr() < start + out.nbytes
                                        for src, _, _ in inputs):
                raise ValueError("Projection output must be writable inference storage disjoint from inputs")
            output = out
        key = x.data_ptr(), weight.data_ptr(), scales.data_ptr()
        if key not in self.maps:
            if len(self.maps) >= 64:
                self.maps.clear()
            self.maps[key] = down.encode_tensormaps(self.rows, n, k, key, self.plan.schedule.tile_rows)
        args = [output, x if self.quant_in else activation_scales]
        if gate is not None:
            args.append(gate)
        if self.workspace:
            if self.workspace.stream != torch.cuda.current_stream():
                raise ValueError("Down multicast requires the workspace stream")
            args.append(self.workspace.counter)
        self.launch(args, (self.maps[key],))
        return output
