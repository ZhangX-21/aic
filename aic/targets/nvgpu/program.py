"""Execute bound GPU kernels with graph buffers and PyTorch runtime guards."""

from threading import Lock

import torch

from aic.core.implementations import implementations
from aic.targets.nvgpu.linalg import TORCH_DTYPE
from aic.targets.nvgpu.common.memory import overlaps_any
from aic.targets.nvgpu import poly


class GpuProgram:
    """arg_align specifies per-argument byte alignment (default 16). Dense inputs may be copied.
    name is the kernel symbol prefix shown in profilers."""

    def __init__(self, mlir_text, out_shapes, block=(32, 8), chip=None, dump_dir=None, name="aic", arg_align=None):
        self.out_shapes = tuple(tuple(s) for s in out_shapes)
        self.out_dtypes = None      # torch dtype of each result as torch recorded it; the MLIR element type dtypes.int8 cannot tell uint8 from int8
        self.strided_input_alignment = {}
        self.strided_pointwise_inputs: tuple[int, ...] = ()
        self.name = name
        self.prog, self.n_in, self.chip, self.specialized = poly.prepare_graph(
            mlir_text, self.out_shapes, chip, dump_dir
        )
        self.strided_inputs = tuple(i for i in range(self.n_in) if self.prog.arg_info[i][1] is not None)
        if self.specialized is not None:
            return
        self._plan_lock = Lock()
        self.module, self.specs, self.arg_align = poly.compile_kernels(self.prog, block, name, self.chip, arg_align, dump_dir)
        self._check_alloc_alignment = any(a > 16 for a in self.arg_align[self.n_in:])
        self.strided_input_alignment, self.strided_pointwise_inputs = poly.input_contracts(
            self.prog, self.specs, self.strided_inputs
        )
        for i, alignment in self.strided_input_alignment.items():
            self.arg_align[i] = alignment
        self.kernel_names = [sp.name for sp in self.specs]

    def _plan(self):
        """Bind kernel arguments and copies to [inputs, outputs, temporaries] once."""
        prog, n_in = self.prog, self.n_in
        self.in_specs = [(prog.arg_shapes[k], TORCH_DTYPE[prog.arg_info[k][0]]) for k in range(n_in)]
        self.in_strides = [prog.arg_info[k][1] for k in range(n_in)]
        self.in_align = self.arg_align[:n_in]
        self.out_specs = [(tuple(shape), self.out_dtypes[j] if self.out_dtypes else TORCH_DTYPE[prog.arg_info[n_in + j][0]],
                           prog.arg_info[n_in + j][1]) for j, shape in enumerate(self.out_shapes)]
        positions = prog.argument_indices()
        slots = {}
        self.tmp_specs = []
        for arr in prog.arrays:
            if arr.alias_of is not None:
                continue
            if arr.is_arg:
                slots[arr.name] = positions[arr.ssa]
            else:
                slots[arr.name] = len(prog.func_args) + len(self.tmp_specs)
                self.tmp_specs.append((tuple(arr.shape), TORCH_DTYPE[arr.dtype]))

        self.arg_idx = [[slots[a.storage_root().name] for a in sp.arrays] for sp in self.specs]
        self.copy_plan = [
            (slots[src.storage_root().name], positions[dst], tuple(src.shape) if src.alias_of is not None else None)
            for src, dst in prog.copies
        ]
        # Publish only after all buffer indices, copies and launchers are ready.
        self.launchers = [poly.bind_kernel(self.module, sp) for sp in self.specs]

    def alloc_outputs(self, dev):
        """Result buffers with the dtype / shape / strides the graph says (torch.empty, so they are safe under CUDA-graph capture)."""
        outputs = [torch.empty(s, dtype=dt, device=dev) if st is None else torch.empty_strided(s, st, dtype=dt, device=dev)
                   for s, dt, st in self.out_specs]
        if self._check_alloc_alignment and any(t.data_ptr() % self.arg_align[self.n_in + j] for j, t in enumerate(outputs)):
            raise ValueError("allocated GPU output does not meet the compiled alignment")
        return outputs

    def run(self, ins, outs, dev=None):
        """Launch all kernels on torch's current stream. No checks: inputs must have the compiled strides and alignment."""
        bufs = list(ins) + list(outs)
        if self.tmp_specs:
            dev = dev or ins[0].device
            bufs += [torch.empty(s, dtype=dt, device=dev) for s, dt in self.tmp_specs]
        for launcher, idx in zip(self.launchers, self.arg_idx):
            launcher([bufs[i] for i in idx])
        for src, dst, shape in self.copy_plan:
            value = bufs[src]
            bufs[dst].copy_(value if shape is None else value.view(shape))

    def _prep(self, t, i):
        shape, dtype = self.in_specs[i]
        if (not isinstance(t, torch.Tensor) or t.device != self.module.device or t.layout != torch.strided
                or t.shape != shape or (t.dtype != dtype and (dtype, t.dtype) != (torch.int8, torch.uint8))):
            raise ValueError(f"input {i} does not match the compiled tensor signature")
        # A raw device pointer does not carry PyTorch's lazy negative bit.
        t = t.resolve_neg()
        st = self.in_strides[i]
        if st is None:
            t = t.contiguous()
            alignment = max(16, self.in_align[i])
            if t.data_ptr() % alignment:
                t = t.clone()
                if t.data_ptr() % alignment:
                    raise ValueError(f"input {i} requires {alignment}-byte alignment")
            return t
        if any(a != b for a, b, n in zip(t.stride(), st, t.shape) if n > 1) or t.data_ptr() % self.in_align[i]:       # the stride of a size-1 dim is arbitrary
            raise ValueError(f"input {i}: compiled for strides {tuple(st)} / {self.in_align[i]}-byte alignment, got "
                             f"{tuple(t.stride())} / pointer % {self.in_align[i]} = {t.data_ptr() % self.in_align[i]}")
        return t

    def __call__(self, *inputs, out=None):
        if self.specialized is not None:
            if out is not None:
                raise ValueError("specialized programs allocate their own outputs")
            return self.specialized(*inputs)
        if not hasattr(self, "launchers"):
            with self._plan_lock:
                if not hasattr(self, "launchers"):
                    self._plan()
        if len(inputs) != self.n_in:
            raise ValueError("unexpected number of GPU inputs")
        dev = self.module.device
        ins = [self._prep(t, i) for i, t in enumerate(inputs)]
        if out is None:
            outs = self.alloc_outputs(dev)
        else:
            outs = list(out)
            if len(outs) != len(self.out_specs):
                raise ValueError("unexpected number of GPU outputs")
            used = list(inputs)
            for j, (t, (shape, dtype, st)) in enumerate(zip(outs, self.out_specs, strict=True)):
                if (not isinstance(t, torch.Tensor) or t.device != dev or t.layout != torch.strided
                        or t.shape != shape or t.dtype != dtype or t.is_neg()
                        or t.data_ptr() % self.arg_align[self.n_in + j]
                        or (not t.is_contiguous() if st is None else tuple(st) != t.stride())
                        or overlaps_any(t, used)):
                    raise ValueError(f"invalid or aliased GPU output {j}")
                used.append(t)
        self.run(ins, outs, dev)
        return outs


def bind_poly(program, fallback, text, out_shapes, out_dtypes, *, block, dump_dir):
    """Prefer the implementation for a complete fusion before general Poly mapping."""
    groups = program.groups
    kind = groups[0].kind if len(groups) == 1 and groups[0].stmts == tuple(program.stmts) else None
    return implementations.bind(kind, backend="nvgpu", route="poly", program=program,
                                fallback=fallback, text=text, out_shapes=out_shapes, out_dtypes=out_dtypes,
                                block=block, dump_dir=dump_dir)


@implementations.register(None, backend="nvgpu", route="poly")
def _compile_poly(program, fallback, text, out_shapes, out_dtypes, block, dump_dir):
    prog = GpuProgram(program, out_shapes, block=block, dump_dir=dump_dir)
    prog.out_dtypes = out_dtypes

    # A cached graph can receive views with identical strides and different base offsets.
    strided = prog.strided_pointwise_inputs
    unaligned = None

    def run_gpu(*args):
        nonlocal unaligned
        # Resolving a negative view can invalidate the strides of both kernel variants.
        for i in prog.strided_inputs:
            if args[i].is_neg():
                return fallback(*args)
        for i, alignment in prog.strided_input_alignment.items():
            if args[i].data_ptr() % alignment:
                return fallback(*args)
        if strided and any(args[i].data_ptr() % 16 for i in strided):
            if unaligned is None:
                align = prog.arg_align.copy()
                for i in strided:
                    align[i] = args[i].element_size()
                variant = GpuProgram(
                    text, out_shapes, block=block, chip=prog.chip, arg_align=align
                )
                variant.out_dtypes = prog.out_dtypes
                unaligned = variant
            return unaligned(*args)
        return prog(*args)

    return run_gpu
