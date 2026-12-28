"""NVIDIA address spaces, shared memory views and byte-addressed memory operations."""

from aic.core.codegen.dtypes import GLOBAL_PTR, SHARED_PTR, float32, float32x4, index, int32, int32x2, int32x4, int64, int8, smem_type
from aic.core.dialects import arith, gpu, llvm, memref, nvvm, vector


# Only for shared buffers whose layout guarantees a full-width aligned access.
_WORD_ALIGNMENT = {int32: 4, float32: 4, int32x2: 8, int32x4: 16, float32x4: 16}


def load_aligned_shared(b, pointer, ty):
    return b.ld(pointer, ty, alignment=_WORD_ALIGNMENT[ty], pointer_type=SHARED_PTR)


def store_aligned_shared(b, value, pointer, ty):
    b.st(value, pointer, ty, alignment=_WORD_ALIGNMENT[ty], pointer_type=SHARED_PTR)


def byte_offset(b, element, stride):
    """Widen the unsigned element index before multiplying by a byte stride."""
    return arith.muli(b, arith.cast(b, element, int64), stride, int64)


class MemoryMixin:
    """Convert GPU addresses and emit loads, stores and asynchronous transfers."""

    def shared(self, address):
        """A 32-bit shared-window byte address in this CTA."""
        return llvm.inttoptr(self, address, int32, SHARED_PTR)

    def shared_index(self, address):
        """Keep an index-sized shared address intact to allow base + offset folding."""
        address64 = arith.cast(self, address, int64)
        return llvm.inttoptr(self, address64, int64, SHARED_PTR)

    def cluster_ptr(self, address):
        return llvm.inttoptr(self, address, int32, nvvm.SHARED_CLUSTER)

    def global_ptr(self, address):
        return llvm.inttoptr(self, address, int64, GLOBAL_PTR)

    def tma_load(self, dst, descriptor, barrier, coordinates, group: nvvm.CTAGroup | None = None, *, multicast_mask=None):
        """Load a tile into cluster shared memory and signal the shared mbarrier."""
        dst_ptr = self.cluster_ptr(dst)
        descriptor_ptr = llvm.inttoptr(self, descriptor)
        nvvm.cp_async_bulk_tensor_shared_cluster_global(self, dst_ptr, descriptor_ptr, barrier, coordinates, group=group,
                                                       multicast_mask=multicast_mask)

    def store_words(self, address, values, shared=False):
        """One aligned 16-byte store."""
        ptr = self.shared(address) if shared else self.global_ptr(address)
        ty = int32x4
        data = vector.from_elements(self, values, ty)
        self.st(data, ptr, ty, alignment=16, pointer_type=ptr.ty)

    def ptr_to_i64(self, pointer):
        """A global pointer argument as the i64 its inline PTX takes."""
        return llvm.ptrtoint(self, pointer, GLOBAL_PTR, int64)

    def smem_view(self, nbytes):
        """The first `nbytes` of the dynamic shared memory, as an i8 memref value (with its type)."""
        dynamic_ty, view_ty = smem_type("?"), smem_type(nbytes)
        dynamic = gpu.dynamic_shared_memory(self, dynamic_ty)
        view = memref.view(self, (dynamic, dynamic_ty), self.index(0), [], view_ty)
        return view, view_ty

    def smem_base(self, nbytes, *, alignment=1):
        """Return the dynamic shared base as an index. Include alignment padding in nbytes."""
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Shared memory alignment must be a positive power of two")
        base = memref.extract_aligned_pointer_as_index(self, self.smem_view(nbytes))
        if alignment == 1:
            return base
        biased = arith.addi(self, base, alignment - 1, index)
        return arith.andi(self, biased, -alignment, index)

    def smem_address(self, nbytes):
        """The 32-bit shared-window address of the dynamic shared memory, as inline PTX takes it (constraint r)."""
        return arith.cast(self, self.smem_base(nbytes), int32)

    def smem_ptr(self, nbytes):
        """The dynamic shared memory (`nbytes` of it) as an !llvm.ptr<3>, for b.ld / b.st with pointer_type=SHARED_PTR."""
        return self.shared_index(self.smem_base(nbytes))

    def gep(self, pointer, offset, ty=int64, pointer_type=GLOBAL_PTR):
        """pointer + offset bytes; offset: an int or an SSA value of type `ty`."""
        byte_offset = offset if isinstance(offset, int) else (offset, ty)
        return llvm.getelementptr(self, pointer, [byte_offset], int8, pointer_type, pointer_type)

    def ld(self, pointer, ty, offset=0, alignment=None, pointer_type=GLOBAL_PTR, **options):
        """The `ty` value at pointer + offset bytes (llvm.load; options: invariant, ordering, syncscope, volatile, ...)."""
        address = self.gep(pointer, offset, pointer_type=pointer_type) if offset else pointer
        return llvm.load(self, address, ty, pointer_type, alignment=alignment, **options)

    def st(self, value, pointer, ty, offset=0, alignment=None, pointer_type=GLOBAL_PTR, **options):
        address = self.gep(pointer, offset, pointer_type=pointer_type) if offset else pointer
        llvm.store(self, value, address, ty, pointer_type, alignment=alignment, **options)
