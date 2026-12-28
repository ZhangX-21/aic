"""Compile and launch standalone GEMM and its optional workspace reduction."""

import ctypes as ct
from functools import lru_cache

import torch

from aic.core.codegen.nvgpu.common.kernel import module
from aic.core.codegen.nvgpu.matmul.common.padding import padding_symbols
from aic.core.codegen.nvgpu.matmul.kernel import MatmulProgram
from aic.core.errors import PolyUnsupported
from aic.targets.nvgpu.cuda import encode_tensor_map
from aic.targets.nvgpu.runtime import Launcher, compile_module


def bind_program(program, target, dump_dir=None):
    if type(program) is not MatmulProgram:
        raise PolyUnsupported("expected a MatmulProgram from emit_program")
    product, reduction = program.product, program.reduction
    if product.requires_initial_output:
        raise PolyUnsupported("standalone GEMM has no initial output")
    if len(program.input_shapes) < 2:
        raise PolyUnsupported("missing GEMM input signature")
    # Offline products may have been planned without the final device profile.
    if product.tensor_maps is not None and not target.supports_tcgen05:
        raise PolyUnsupported("tcgen05 requires an architecture-specific SM100 target")
    if product.smem > target.profile.shared_per_block:
        raise PolyUnsupported("product shared memory exceeds the target block limit")
    if program._emission != program._binding_fields():
        raise PolyUnsupported("bind the unmodified result of emit_program")
    functions = [product.text] + ([reduction.text] if reduction else [])
    if program.padding:
        functions.extend(program.padding.functions())

    def patch(ptx):
        return product.tensor_maps.patch(ptx, program.name, 3)

    mod = compile_module(module(functions), target.chip, patch=patch if product.tensor_maps else None, dump_dir=dump_dir)
    launch = (bind_tensor_maps(product.tensor_maps, mod, program.name, product, 3) if product.tensor_maps else
              Launcher(mod, program.name, product.grid, product.block, product.smem, 3, product.scalars))
    launch = bind_stages(program, mod, launch)

    def run(a, b, *extras):
        if len(extras) != program.extra_count:
            raise ValueError("unexpected number of GEMM epilogue operands")
        for t, shape in zip((a, b, *extras), program.input_shapes, strict=True):
            if (not isinstance(t, torch.Tensor) or t.device != mod.device or t.dtype != torch.float32
                    or t.shape != shape or t.layout != torch.strided or not t.is_contiguous()
                    or t.is_neg() or t.data_ptr() % 16):
                raise ValueError("expected aligned dense FP32 tensors matching the compiled GEMM")
        out = a.new_empty((a.shape[0], b.shape[1]))
        launch([a, b, out, *extras])
        return [out]

    return run


def bind_stages(program, mod, product):
    """Use the same pack, product and reduction sequence in tuning and execution."""
    reduction = program.reduction
    if reduction:
        nargs = 4 if program.padding and program.padding.peel_tail else 2 + program.extra_count
        finish = Launcher(mod, program.reduction_name, reduction.grid, reduction.block, reduction.smem, nargs)

        def launch(inputs):
            a, b, out, *extras = inputs
            scratch = out.new_empty(program.workspace)
            product([a, b, scratch])
            finish([scratch, out, *extras])
    else:
        launch = product

    return _bind_padding(program.padding, mod, program.name, launch) if program.padding else launch


def _bind_padding(padding, mod, name, product):
    pack_name, crop_name = padding_symbols(name, padding)
    if padding.pack:
        pack = Launcher(mod, pack_name, padding.pack.grid, padding.pack.block, 0, 2 * len(padding.packed_inputs))
    if padding.crop:
        crop = Launcher(mod, crop_name, padding.crop.grid, padding.crop.block, 0, 2)

    def launch(inputs):
        operands = list(inputs[:2])
        out = inputs[2]
        if padding.pack:
            sources = [inputs[i] for i in padding.packed_inputs]
            for i in padding.packed_inputs:
                operands[i] = out.new_empty(padding.shapes[i])
            pack(sources + [operands[i] for i in padding.packed_inputs])
        z = out.new_empty(padding.shapes[2]) if padding.crop else out
        residual = operands if padding.peel_tail else ()
        product([*operands, z, *residual])
        if padding.crop:
            crop([z, out])

    return launch


def bind_tensor_maps(maps, module, name, kernel, nargs):
    launch = Launcher(module, name, kernel.grid, kernel.block, kernel.smem, nargs, n_blobs=1)

    @lru_cache(maxsize=64)
    def encode_tensor_maps(a, b, c):
        blob = (ct.c_ubyte * 512)()

        def encode_tile(slot, base, dtype, dims, strides, box, swizzle=3):
            descriptor = encode_tensor_map(base, dtype, dims, strides, box, swizzle,
                                           promotion=3 if dtype == 11 else 0)
            ct.memmove(ct.byref(blob, slot * 128), descriptor, 128)

        # CUDA tensor map types TFLOAT32 (11) and FLOAT32 (7). B uses 128B swizzle
        # with a 32B atom (4), providing an MN-major operand directly from [K,N].
        rows = 64 if maps.paired else maps.block_m
        encode_tile(0, a, 11, (maps.k, maps.m), (4 * maps.k,), (32, rows))
        groups, tail = divmod(maps.n, 32)
        if tail:
            # A 2D box masks the final columns without a separate tail map.
            encode_tile(1, b, 11, (maps.n, maps.k), (4 * maps.n,), (32, 32), 4)
        else:
            strides = (4 * maps.n, 128)
            for slot, width in ((1, maps.b_columns // 32), (3, 2)):
                encode_tile(slot, b, 11, (32, maps.k, groups), strides, (32, 32, width), 4)
        if maps.parts > 1:
            # Separate planes keep clipped M tails from spilling into the next partition.
            encode_tile(2, c, 7, (maps.n, maps.m, maps.parts), (4 * maps.n, 4 * maps.n * maps.m), (32, rows, 1))
        else:
            encode_tile(2, c, 7, (maps.n, maps.m), (4 * maps.n,), (32, rows))
        return blob

    def launch_gemm(tensors):
        blob = encode_tensor_maps(*(t.data_ptr() for t in tensors[:3]))
        launch(tensors, (blob,))

    return launch_gemm
