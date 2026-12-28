"""Tensor memory addressing, reduction loops and output packing for tcgen05 matrix multiplication."""

from aic.core.codegen.dtypes import GENERIC_PTR, SHARED_PTR, float32, index, int32, int64, vector
from aic.core.codegen.nvgpu.common.intrinsics import bf16x2
from aic.core.codegen.packing import as_float
from aic.core.dialects import arith, gpu, llvm, nvvm


# One 128-byte swizzle pattern spans eight rows of an operand tile.
SWIZZLED_TILE_ALIGNMENT = 8 * 128


# Shared-memory matrix descriptor fields above the 16-byte base address.
K_MAJOR_LAYOUT = (1 << 16) | (64 << 32) | (1 << 46) | (2 << 61)
TF32_MN_MAJOR_LAYOUT = (256 << 16) | (32 << 32) | (1 << 46) | (1 << 61)
_ACCUMULATOR_CHUNK = vector(32, int32)


def mma_f32_descriptor(m, n, *, tf32):
    """FP32 accumulation for FP8 or TF32 inputs. TF32 uses an MN-major B tile."""
    descriptor = (1 << 4) | ((n >> 3) << 17) | ((m >> 4) << 24)
    if tf32:
        descriptor |= (2 << 7) | (2 << 10) | (1 << 16)
    return descriptor


def tensor_map_addresses(b, base, count):
    """Addresses of consecutive 128-byte tensor maps in the kernel parameter."""
    first = llvm.ptrtoint(b, base, GENERIC_PTR, int64)
    return [first] + [arith.addi(b, first, i * 128, int64) for i in range(1, count)]


def prefetch_tensor_maps(b, *addresses):
    for address in addresses:
        nvvm.prefetch(b, llvm.inttoptr(b, address), tensormap=True)


def mbarrier_ptr(b, base, slot):
    address = arith.addi(b, base, slot * 8, index)
    return b.shared(arith.cast(b, address, int32))


def init_gemm_barriers(b, base, count):
    """Initialize consecutive single-arrival barriers from one thread."""
    for i in range(count):
        nvvm.mbarrier_init(b, mbarrier_ptr(b, base, i), b.i32(1))
    nvvm.fence_mbarrier_init(b)


def tmem_ptr_from_column(b, column):
    """Convert an i32 tensor memory column address to an NVVM tensor memory pointer."""
    return llvm.inttoptr(b, column, int32, nvvm.TMEM)


def allocate_tmem(b, slot, columns, group):
    nvvm.tcgen05_alloc(b, slot, b.i32(columns), group=group)
    nvvm.tcgen05_relinquish_alloc_permit(b, group=group)


def sync_tmem_allocation(b):
    """Publish a single-CTA allocation before other warps load its address."""
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC)
    gpu.barrier(b)
    nvvm.tcgen05_fence(b, nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC)


def deallocate_tmem(b, column, columns, group):
    nvvm.tcgen05_dealloc(b, tmem_ptr_from_column(b, column), b.i32(columns), group=group)


def load_accumulator_chunks(b, base, offset, count=1):
    """Issue all 32-column TMEM loads before waiting once for the batch."""
    chunks = []
    for i in range(count):
        column = arith.addi(b, base, offset + i * 32, int32)
        ptr = tmem_ptr_from_column(b, column)
        chunks.append(nvvm.tcgen05_ld(b, ptr, nvvm.Tcgen05LdStShape.SHAPE_32X32B, _ACCUMULATOR_CHUNK))
    nvvm.tcgen05_wait(b, nvvm.Tcgen05WaitKind.LOAD)
    return chunks


def accumulator_words(b, chunk):
    return [llvm.extractelement(b, chunk, b.i32(i), _ACCUMULATOR_CHUNK) for i in range(32)]


def wait_output_buffer(b, leader):
    """Wait for the previous TMA read of this double-buffered output tile."""
    b.if_(leader, lambda: nvvm.cp_async_bulk_wait_group(b, 1, read=True))
    nvvm.barrier(b, barrier_id=b.i32(1), number_of_threads=b.i32(128))


def publish_output_tile(b, leader, issue_store):
    """Make the 128 writers' shared stores visible before the leader issues TMA."""
    nvvm.fence_proxy(b, nvvm.ProxyKind.ASYNC_SHARED, space=nvvm.SharedSpace.SHARED_CTA)
    nvvm.barrier(b, barrier_id=b.i32(1), number_of_threads=b.i32(128))

    def commit():
        issue_store()
        nvvm.cp_async_bulk_commit_group(b)

    b.if_(leader, commit)


def emit_k_blocks(b, count, body):
    """Fold stage selection and parity for short tcgen05 pipelines. Bound code growth for long reductions."""
    if count <= 8:
        for k in range(count):
            body(b.index(k))
    else:
        b.for_(b.index(0), b.index(count), b.index(1), body)


def pack_bf16_accumulators(b, values, scale=None, columns=()):
    """One 16-byte output vector from eight tcgen05 accumulator words."""
    floats = [as_float(b, word) for word in values]
    if scale is not None:
        floats = [arith.mulf(b, value, scale, float32) for value in floats]
    if columns:
        floats = [arith.mulf(b, value, as_float(b, col), float32) for value, col in zip(floats, columns)]
    return [bf16x2(b, hi, lo) for lo, hi in zip(floats[::2], floats[1::2])]


def tile_base(b, nbytes):
    """The dynamic shared memory from its first 1024 byte boundary (the operand tiles are 128 B swizzled; SMEM counts the 1024 bytes of slack)."""
    raw = b.smem_ptr(nbytes)
    zero_const = b.i32(0)
    raw_addr = llvm.ptrtoint(b, raw, SHARED_PTR, int32)
    raw_delta = arith.subi(b, zero_const, raw_addr, int32)
    pad = arith.andi(b, raw_delta, 1023, int32)
    return b.gep(raw, pad, int32, pointer_type=SHARED_PTR)
