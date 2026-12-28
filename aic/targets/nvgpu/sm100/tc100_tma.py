"""SM100 FP8 persistent CTA pair runtime and tensor maps."""
from aic.core.codegen.nvgpu.common.kernel import module
from aic.core.codegen.nvgpu.common.ptx import tensor_map_param
from aic.core.codegen.nvgpu.matmul.common.fp8 import validate_fp8_tile
from aic.core.codegen.nvgpu.matmul.tcgen05.persistent import emit_persistent_cta_pair_gemm
from aic.sched.nvgpu.sm100.matmul.fp8 import choose_pairs

from .fp8_runtime import fp8_operands


def encode_tensormaps(M, N, K, BNH, bases):
    """The five tensor maps (128 bytes each) for the tensors at `bases` = (a, b, c): A [M,K] e4m3 box 128 x 128, B [N,K] e4m3 box
    128 x BN/2, C [M,N] bf16 box 64 x 128, B again with a box of BN/4 rows (half tiles), all with 128 B swizzle, and C with a box of 32 columns (64 B swizzle) for the last chunk of a BN that is not a multiple of 64. cuTensorMapEncodeTiled is called through the driver library."""
    from aic.targets.nvgpu.cuda import encode_tensor_map

    def enc(rows, cols, box_cols, box_rows, dtype, elem_bytes, swizzle=3, base=0):
        # Only the two UINT8 inputs use 256-byte L2 promotion.
        return bytes(encode_tensor_map(base, dtype, (cols, rows), (cols * elem_bytes,),
                                       (box_cols, box_rows), swizzle, promotion=3 if dtype == 0 else 0))

    pa, pb, pc = bases
    return (enc(M, K, 128, 128, 0, 1, base=pa) + enc(N, K, 128, BNH, 0, 1, base=pb) + enc(M, N, 64, 128, 9, 2, base=pc)
            + enc(N, K, 128, BNH // 2, 0, 1, base=pb) + enc(M, N, 32, 128, 9, 2, swizzle=2, base=pc))        # the 5th: C with a box of 32 columns, 64 B swizzle (swizzle 128B = 3, 64B = 2)


def pack_scales(sc, block_rows=None):
    """UE8M0 scale bytes [rows, K/128] (byte e = 2^(e-127); A: one per row and 128 k, B: one per 128 x 128 block, [N/128, K/128]) -> int32 words
    [rows, K/512] the block scaled kernel reads as they are (the four k-blocks of a row are one little endian word; the kernel's scale warp does the
    row permutation of tcgen05.cp 32x128b and the broadcast over the 128 rows of a B block itself, so aligned contiguous inputs only need a view).
    K must be a multiple of 512, rows of A of 256 and N of 128. `block_rows` is accepted for compatibility and unused."""
    import torch

    # Contiguous slices may retain a byte offset. Flatten before reinterpreting
    # so an arbitrary stride on a singleton row cannot invalidate the view.
    data = sc.contiguous().view(-1)
    if data.storage_offset() % 4 or data.data_ptr() % 4:
        data = data.clone()
    return data.view(torch.int32).view(sc.shape[0], sc.shape[1] // 4)


class Tc100Gemm2:
    """Persistent 2-CTA sm_100 FP8 GEMM (emit_persistent_cta_pair_gemm). g = Tc100Gemm2(M, N, K, BN, stages, pairs, scaled);
    g(a, b[, scale_a, scale_b]) -> bf16 [M, N]. M must be a multiple of 256. scaled="block": scale_a, scale_b are the outputs of pack_scales.
    The tensor maps of a call are encoded on the host (cuTensorMapEncodeTiled, about 15 us) and cached by the data pointers of a, b and the output."""

    def __init__(self, M, N, K, BN=256, stages=4, pairs=None, scaled=False):
        from aic.targets.nvgpu.runtime import Launcher, PtxModule, compile_to_ptx

        if pairs is None:
            validate_fp8_tile(2, stages, (256, BN, 128), (M, N, K), scaled)
            pairs = choose_pairs(M, N, K, BN)
        name, text, self.grid, self.block, self.smem = emit_persistent_cta_pair_gemm(M, N, K, BN, stages, pairs, "tc100_gemm2", scaled=scaled)
        self.text = module([text])
        n_t = 5 if scaled else 3
        self.ptx = tensor_map_param(compile_to_ptx(self.text, "sm_100a", "ptx88"), n_t, 640)
        self.module = PtxModule(self.ptx)
        self.launcher = Launcher(self.module, name, self.grid, self.block, self.smem, n_t, n_blobs=1)
        self.shape, self.scaled, self.BN = (M, N, K), scaled, BN
        self._maps = {}

    def _blob(self, a, b, out):
        import ctypes

        key = (a.data_ptr(), b.data_ptr(), out.data_ptr())
        blob = self._maps.get(key)
        if blob is None:
            M, N, K = self.shape
            if len(self._maps) > 64:       # a few buffer sets are normal; do not grow without bound when the caller allocates fresh tensors
                self._maps.clear()
            blob = (ctypes.c_ubyte * 640).from_buffer_copy(encode_tensormaps(M, N, K, self.BN // 2, key))
            self._maps[key] = blob
        return blob

    def __call__(self, a, b, scale_a=None, scale_b=None, out=None):
        args = fp8_operands(self, a, b, scale_a, scale_b, out)
        self.launcher(args, (self._blob(*args[:3]),))
        return args[2]
