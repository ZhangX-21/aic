"""Low-level helpers: load PTX with the driver API, launch, and inspect SASS.

Self-contained (needs only torch + ctypes + CUDA toolkit binaries ptxas/cuobjdump).
Run with LD_LIBRARY_PATH starting at the real driver directory (for example
/usr/lib64) when the container ships a CUDA compat libcuda.
"""

import collections
import ctypes
import os
import re
import shutil
import subprocess
import tempfile

import torch

CUDA_BIN = os.environ.get("CUDA_BIN") or os.path.dirname(shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas")
ARCH = "sm_%d%d" % torch.cuda.get_device_capability(0) if torch.cuda.is_available() else ""
# sm_100 needs PTX ISA 8.7 or newer; older targets keep 8.0
PTX_VERSION = "8.8" if ARCH and int(ARCH[3:]) >= 100 else "8.0"
PTX_HEADER = f".version {PTX_VERSION}\n.target {ARCH}\n.address_size 64\n"
_MAX_DYN_SMEM = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES


class Module:
    def __init__(self, ptx):
        self.lib = ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device="cuda")  # make torch's primary context current
        self.mod = ctypes.c_void_p()
        rc = self.lib.cuModuleLoadData(ctypes.byref(self.mod), ptx.encode())
        if rc:
            raise RuntimeError(f"cuModuleLoadData failed: {rc}")

    def function(self, name, dyn_smem=0):
        fn = ctypes.c_void_p()
        rc = self.lib.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode())
        if rc:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed: {rc}")
        if dyn_smem > 48 * 1024:
            rc = self.lib.cuFuncSetAttribute(fn, _MAX_DYN_SMEM, dyn_smem)
            if rc:
                raise RuntimeError(f"cuFuncSetAttribute({dyn_smem}) failed: {rc}")
        return fn

    def launch(self, fn, grid, block, args, dyn_smem=0):
        """args: list of ints (u32), floats are not supported (pass bit patterns)
        or torch tensors (passed as u64 device pointers)."""
        vals = []
        for a in args:
            if isinstance(a, torch.Tensor):
                vals.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, tuple) and a[0] == "u64":
                vals.append(ctypes.c_uint64(a[1]))
            else:
                vals.append(ctypes.c_uint32(a & 0xFFFFFFFF))
        params = (ctypes.c_void_p * len(vals))(
            *[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = self.lib.cuLaunchKernel(fn, *grid, *block, dyn_smem, stream, params, None)
        if rc:
            raise RuntimeError(f"cuLaunchKernel failed: {rc}")


def sass_histogram(ptx):
    """Assemble with ptxas and return Counter of SASS opcodes (first token before '.')."""
    with tempfile.TemporaryDirectory() as d:
        p, c = os.path.join(d, "k.ptx"), os.path.join(d, "k.cubin")
        open(p, "w").write(ptx)
        subprocess.run([f"{CUDA_BIN}/ptxas", f"-arch={ARCH}", "-O3", p, "-o", c],
                       check=True, stdout=subprocess.PIPE)
        out = subprocess.run([f"{CUDA_BIN}/cuobjdump", "-sass", c], check=True,
                             capture_output=True, text=True).stdout
    hist = collections.Counter()
    for line in out.splitlines():
        m = re.match(r"\s*/\*[0-9a-fA-F]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", line)
        if m:
            hist[m.group(1)] += 1
    return hist


def f32_bits(x):
    import struct
    return struct.unpack("<I", struct.pack("<f", x))[0]
