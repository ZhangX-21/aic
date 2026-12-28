"""CUDA Driver ABI, module handles, launch arguments and tensor descriptors."""

import ctypes as ct
from functools import cache

_CLUSTER_DIMENSION = 4
_PROGRAMMATIC_STREAM_SERIALIZATION = 6


class _LaunchAttribute(ct.Structure):
    # CUlaunchAttribute has a padded ID and a 64-byte union. Both attributes
    # used here store unsigned integers starting at the first word of the union.
    _fields_ = [("id", ct.c_uint), ("pad", ct.c_uint), ("words", ct.c_uint * 16)]


class LaunchConfig(ct.Structure):
    """CUlaunchConfig with one attribute kept alive by its typed pointer."""

    _fields_ = [(key, ct.c_uint) for key in ("gx", "gy", "gz", "bx", "by", "bz", "smem")] + [
        ("stream", ct.c_void_p), ("attrs", ct.POINTER(_LaunchAttribute)), ("n", ct.c_uint),
    ]

    @classmethod
    def _make(cls, grid, block, smem, attr_id, values):
        attr = _LaunchAttribute(id=attr_id)
        attr.words[:len(values)] = values
        return cls(*grid, *block, smem, None, ct.pointer(attr), 1)

    @classmethod
    def pdl(cls, grid, block, smem):
        return cls._make(grid, block, smem, _PROGRAMMATIC_STREAM_SERIALIZATION, (1,))

    @classmethod
    def cluster(cls, grid, block, smem, dimensions):
        return cls._make(grid, block, smem, _CLUSTER_DIMENSION, dimensions)


_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14


@cache
def driver():
    return ct.CDLL("libcuda.so.1")


def _check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} failed: {rc}")


def load_module(lib, image):
    handle = ct.c_void_p()
    data = image.encode() if isinstance(image, str) else image
    _check(lib.cuModuleLoadData(ct.byref(handle), data), "cuModuleLoadData")
    return handle


def unload_module(lib, handle):
    _check(lib.cuModuleUnload(handle), "cuModuleUnload")


def get_function(lib, handle, name):
    fn = ct.c_void_p()
    _check(lib.cuModuleGetFunction(ct.byref(fn), handle, name.encode()), f"cuModuleGetFunction({name})")
    return fn


def set_dynamic_smem(lib, fn, size):
    _check(lib.cuFuncSetAttribute(fn, _MAX_DYNAMIC_SHARED_SIZE_BYTES, size), f"cuFuncSetAttribute(smem={size})")


def allow_nonportable_cluster(lib, fn):
    _check(lib.cuFuncSetAttribute(fn, _NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1), "cuFuncSetAttribute(non-portable cluster)")


def set_smem_carveout(lib, fn, percent):
    _check(lib.cuFuncSetAttribute(fn, _PREFERRED_SHARED_MEMORY_CARVEOUT, percent), "cuFuncSetAttribute(carveout)")


def max_active_clusters(lib, fn, cfg):
    count = ct.c_int()
    _check(lib.cuOccupancyMaxActiveClusters(ct.byref(count), fn, ct.byref(cfg)), "cuOccupancyMaxActiveClusters")
    return count.value


def launch_api(lib, pdl):
    return lib.cuLaunchKernelEx if pdl else lib.cuLaunchKernel


def launch_arguments(fn, grid, block, smem, n_tensors, scalars, n_blobs, pdl):
    """Keep the driver argument storage alive for exactly one concurrent launch."""
    ptrs = [ct.c_void_p() for _ in range(n_tensors)]
    slots = n_tensors + len(scalars) + n_blobs
    params = (ct.c_void_p * slots)(*map(ct.addressof, (*ptrs, *scalars)))
    if pdl:
        cfg = LaunchConfig.pdl(grid, block, smem)
        driver_args = (ct.byref(cfg), fn, params, None)
    else:
        cfg = ct.c_void_p()
        driver_args = (fn, *grid, *block, smem, cfg, params, None)
    return ptrs, params, cfg, driver_args


def encode_tensor_map(base, dtype, dims, strides, box, swizzle=3, promotion=3):
    """Encode one CUDA tiled descriptor. Strides are in bytes, inner stride implicit."""
    rank = len(dims)
    if not 1 <= rank <= 5 or len(strides) != rank - 1 or len(box) != rank:
        raise ValueError("inconsistent CUDA tensor map rank")
    descriptor = (ct.c_ubyte * 128)()
    rc = driver().cuTensorMapEncodeTiled(
        descriptor, dtype, rank, ct.c_void_p(base), (ct.c_uint64 * rank)(*dims),
        (ct.c_uint64 * (rank - 1))(*strides), (ct.c_uint32 * rank)(*box),
        (ct.c_uint32 * rank)(*([1] * rank)), 0, swizzle, promotion, 0)
    _check(rc, "cuTensorMapEncodeTiled")
    return descriptor
