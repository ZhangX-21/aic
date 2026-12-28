"""GPU toolchain glue: MLIR gpu.module -> PTX text -> CUDA driver launch."""

import ctypes as ct
import os
import re
from collections import deque
from pathlib import Path
from threading import Lock

import torch

from mlir import ir
from mlir.passmanager import PassManager

from aic.targets.nvgpu import cuda
from aic.core.dialects import gpu, nvvm
from aic.sched.nvgpu.target import NvidiaTarget, native_chip, require_supported_device

GPU_TO_PTX = (
    "builtin.module("
    "nvvm-attach-target{{chip={chip} features=+{ptx} O=3}},"
    "gpu.module(convert-nvgpu-to-nvvm,convert-scf-to-cf,convert-vector-to-llvm,"
    "convert-gpu-to-nvvm{{use-bare-ptr-memref-call-conv=1}},"
    "reconcile-unrealized-casts),"
    "gpu-module-to-binary{{format=isa}})"
)

_ASM_RE = re.compile(r'assembly = "((?:[^"\\]|\\.)*)"', re.S)
_HEX_RE = re.compile(r"\\([0-9A-Fa-f]{2})")


def _cap_registers(mod, maxreg):
    """Attach the limit before lowering so cluster and thread attributes compose."""
    if not 1 <= maxreg <= 255:
        raise ValueError("AIC_MAXREG must be in [1, 255]")
    limit = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), maxreg)
    for container in mod.body.operations:
        if container.operation.name != gpu.MODULE:
            continue
        for fn in container.regions[0].blocks[0].operations:
            if fn.operation.name != gpu.FUNC:
                continue
            if nvvm.MAXNREG in fn.attributes and fn.attributes[nvvm.MAXNREG] != limit:
                raise ValueError("AIC_MAXREG conflicts with kernel register limit")
            fn.attributes[nvvm.MAXNREG] = limit


def compile_to_ptx(module_text, chip="sm_100a", ptx_version=None):
    """gpu.module text -> PTX source string (all kernels in one module)."""
    target = NvidiaTarget(native_chip(chip))
    with ir.Context():
        mod = ir.Module.parse(module_text)
        if maxreg := os.environ.get("AIC_MAXREG"):
            _cap_registers(mod, int(maxreg))
        PassManager.parse(GPU_TO_PTX.format(chip=target.chip, ptx=ptx_version or target.ptx_version)).run(mod.operation)
        for op in mod.body.operations:
            if op.operation.name != gpu.BINARY:
                continue
            match = _ASM_RE.search(str(op.attributes["objects"][0]))
            if match:
                return _HEX_RE.sub(lambda m: chr(int(m[1], 16)), match[1])
    raise RuntimeError("no PTX produced")


def kernels_ptx(funcs, chip="sm_100a", ptx_version=None):
    """PTX of the gpu.func texts `funcs` (one text or a list), compiled as one gpu.module."""
    from aic.core.codegen.nvgpu.common.kernel import module

    return compile_to_ptx(module([funcs] if isinstance(funcs, str) else funcs), chip, ptx_version)


def compile_module(source, chip="sm_100a", ptx_version=None, *, patch=None, dump_dir=None, cubin=None):
    """Compile one module, apply its explicit ABI patch and load the selected image."""
    if dump_dir:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
        Path(dump_dir, "gpu_kernels.mlir").write_text(source)
    ptx = compile_to_ptx(source, chip, ptx_version)
    if patch:
        ptx = patch(ptx)
    if dump_dir:
        Path(dump_dir, "kernels.ptx").write_text(ptx)
    return PtxModule(Path(cubin).read_bytes() if cubin else ptx)


def load_kernels(funcs, chip="sm_100a", ptx_version=None, patch=None, *, dump_dir=None):
    """Wrap one or more emitted functions in a single module and bind it."""
    from aic.core.codegen.nvgpu.common.kernel import module

    source = module([funcs] if isinstance(funcs, str) else funcs)
    return compile_module(source, chip, ptx_version, patch=patch, dump_dir=dump_dir)


class PtxModule:
    """Load PTX text or cubin bytes into the current CUDA context."""

    def __init__(self, ptx):
        require_supported_device()
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.lib = cuda.driver()
        torch.empty(1, device="cuda")  # Activate PyTorch's primary context without a fill kernel.
        self.mod = cuda.load_module(self.lib, ptx)
        self.fns = {}
        self._smem_limits = {}
        self._function_lock = Lock()

    def unload(self):
        """Release a temporary module once all launches have completed."""
        cuda.unload_module(self.lib, self.mod)

    def function(self, name, smem=0, nonportable_cluster=False):
        # Driver calls release the GIL. Serialize lookup and monotonic limit
        # updates for this module only, never the actual launches.
        with self._function_lock:
            return self._function(name, smem, nonportable_cluster)

    def _function(self, name, smem, nonportable_cluster):
        if name not in self.fns:
            self.fns[name] = cuda.get_function(self.lib, self.mod, name)
        fn = self.fns[name]
        # The limit belongs to the function. A smaller launch must not lower it for existing launchers.
        if smem > self._smem_limits.get(name, 47 * 1024):
            cuda.set_dynamic_smem(self.lib, fn, smem)
            self._smem_limits[name] = smem
        if nonportable_cluster:
            cuda.allow_nonportable_cluster(self.lib, fn)
        return fn

    def launch(self, name, grid, block, tensors, smem=0, scalars=()):
        """Launch once. For repeated calls, construct a Launcher and reuse it."""
        tensors = tuple(tensors)
        Launcher(self, name, grid, block, smem, len(tensors), scalars)(tensors)


class Launcher:
    """Reuse the argument storage and refresh tensor pointers on the current PyTorch stream."""

    def __init__(self, mod, name, grid, block, smem, n_tensors, scalars=(), n_blobs=0, pdl=False, nonportable_cluster=False):
        self.dev = mod.device.index
        if torch.cuda.current_device() != self.dev:
            raise RuntimeError("bind Launcher on the CUDA module's device")
        self.lib = mod.lib
        self.fn = mod.function(name, smem, nonportable_cluster)
        self.name = name
        self.grid, self.block, self.smem = tuple(grid), tuple(block), smem
        self._n_tensors = n_tensors
        self._scalars = tuple(ct.c_longlong(int(v)) for v in scalars)
        first = n_tensors + len(self._scalars)
        self._blob_slots = range(first, first + n_blobs)
        self._pdl = pdl
        self._current_device = torch._C._cuda_getDevice
        self._current_stream = torch._C._cuda_getCurrentRawStream
        self._launch = cuda.launch_api(self.lib, pdl)
        self._available = deque([self._arguments()])

    def _arguments(self):
        return cuda.launch_arguments(self.fn, self.grid, self.block, self.smem, self._n_tensors,
                                     self._scalars, len(self._blob_slots), self._pdl)

    def __call__(self, tensors, blobs=()):
        if self._current_device() != self.dev:
            raise RuntimeError("launch on the CUDA module's device")
        # A single deque pop leases the slots even across reentry and GIL release.
        try:
            args = self._available.pop()
        except IndexError:
            args = self._arguments()
        ptrs, params, cfg, driver_args = args
        try:
            for ptr, tensor in zip(ptrs, tensors, strict=True):
                ptr.value = tensor.data_ptr()
            if self._blob_slots or blobs:
                for i, blob in zip(self._blob_slots, blobs, strict=True):
                    params[i] = ct.addressof(blob)
            stream = self._current_stream(self.dev)
            if self._pdl:
                cfg.stream = stream
            else:
                cfg.value = stream
            rc = self._launch(*driver_args)
            if rc:
                api = "cuLaunchKernelEx" if self._pdl else "cuLaunchKernel"
                raise RuntimeError(f"{api}({self.name}) failed: {rc}")
        finally:
            self._available.append(args)
