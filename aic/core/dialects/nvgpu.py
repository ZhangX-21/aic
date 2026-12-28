"""Builders for the NVGPU dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/NVGPU/IR/NVGPUOps.td), one per op, printed
in the op's assemblyFormat; the dotted mnemonics are named with underscores (nvgpu.mbarrier.arrive.expect_tx is
mbarrier_arrive_expect_tx).

Operands are SSA names; every type the format prints is a parameter (the dialect types in full, `!nvgpu.mbarrier.group<...>`,
built with the *_type helpers below). Indices and coordinates are lists of index SSA names. Optional operands (predicate,
multicast mask, ...) and the unit / defaulted attributes are keyword-only and left out of the text when unset. The rounding
and saturation modes of extf / truncf / rcp are NVVM enums, given by keyword ("rz", "satfinite").
"""

import sys

from ..dtypes import int1, int32
from ..ir import asm
from ..ir.asm import check_access, matrix_shape
from ..ir.builder import BoundDialect, Value

DEVICE_ASYNC_TOKEN = "!nvgpu.device.async.token"
MBARRIER_TOKEN = "!nvgpu.mbarrier.token"
WORKGROUP = "#gpu.address_space<workgroup>"


def on(builder):
    """This dialect bound to `builder`: nvgpu.on(builder).device_async_create_group([t]) is
    nvgpu.device_async_create_group(builder, [t])."""
    return BoundDialect(sys.modules[__name__], builder)


# --- types -----------------------------------------------------------------------------------------------------------

def mbarrier_group_type(memory_space=WORKGROUP, num_barriers=1):
    """!nvgpu.mbarrier.group: `num_barriers` mbarriers in `memory_space`; num_barriers 1 (the default) is not printed."""
    count = f", num_barriers = {num_barriers}" if num_barriers != 1 else ""
    return f"!nvgpu.mbarrier.group<memorySpace = {memory_space}{count}>"


def tensormap_descriptor_type(tensor, swizzle="none", l2promo="none", oob="zero", interleave="none"):
    """!nvgpu.tensormap.descriptor of the box memref type `tensor`; swizzle none / swizzle_32b / swizzle_64b / swizzle_128b,
    l2promo none / l2promo_64b / l2promo_128b / l2promo_256b, oob zero / nan, interleave none / interleave_16b / interleave_32b."""
    return (f"!nvgpu.tensormap.descriptor<tensor = {tensor}, swizzle = {swizzle}, l2promo = {l2promo}, oob = {oob}, "
            f"interleave = {interleave}>")


def warpgroup_descriptor_type(tensor):
    return f"!nvgpu.warpgroup.descriptor<tensor = {tensor}>"


def warpgroup_accumulator_type(fragmented):
    """!nvgpu.warpgroup.accumulator of the vector type `fragmented` (vector<64x128xf32>)."""
    return f"!nvgpu.warpgroup.accumulator<fragmented = {fragmented}>"


def _optional(keyword, value, comma=True):
    return "" if value is None else f"{', ' if comma else ' '}{keyword} = {value}"


def _props(entries):
    """The prop-dict of the properties that differ from their default, as MLIR prints it: each property in its own syntax
    (enums as their keyword), in the op's argument order and without braces, `<rnd = rz, relu = true>`."""
    shown = [f"{k} = {v}" for k, v in entries if v is not None]
    return f" <{', '.join(shown)}>" if shown else ""


def _bool(flag):
    return "true" if flag else None


# --- asynchronous copies ---------------------------------------------------------------------------------------------

def device_async_copy(builder, src, src_indices, dst, dst_indices, dst_elements, src_type, dst_type, *, src_elements=None,
                      bypass_l1=False):
    """nvgpu.device_async_copy (cp.async) of `dst_elements` elements from src[src_indices] (global) to dst[dst_indices]
    (shared); src_elements: an index SSA value, the elements actually read (the rest are zero filled). Returns the token."""
    check_access("nvgpu.device_async_copy", (src, src_type), src_indices)
    check_access("nvgpu.device_async_copy", (dst, dst_type), dst_indices)
    text = (f"nvgpu.device_async_copy {src}[{', '.join(src_indices)}], {dst}[{', '.join(dst_indices)}], {dst_elements}"
            + (f", {src_elements}" if src_elements is not None else "") + (" bypassL1" if bypass_l1 else "") + f" : {src_type} to {dst_type}")
    return Value(builder.create(text), DEVICE_ASYNC_TOKEN)


def device_async_create_group(builder, tokens):
    """nvgpu.device_async_create_group of the copy tokens; returns the group token."""
    name = builder.create(f"nvgpu.device_async_create_group {', '.join(tokens)}")
    return Value(name, DEVICE_ASYNC_TOKEN)


def device_async_wait(builder, token, *, num_groups=None):
    """nvgpu.device_async_wait for the group `token`; num_groups: the groups that may stay in flight."""
    return builder.create(f"nvgpu.device_async_wait {token}" + _optional("numGroups", num_groups, comma=False), results=0)


# --- matrix ops ------------------------------------------------------------------------------------------------------

def ldmatrix(builder, src, indices, src_type, result_type, num_tiles, transpose=False):
    """nvgpu.ldmatrix: `num_tiles` 8x8 tiles from the shared memref src[indices] into the warp's registers."""
    check_access("nvgpu.ldmatrix", (src, src_type), indices)
    text = (f"nvgpu.ldmatrix {src}[{', '.join(indices)}] numTiles = {num_tiles} transpose = {str(bool(transpose)).lower()} : "
            f"{src_type} -> {result_type}")
    return Value(builder.create(text), result_type)


def _mma_types(a_type, b_type, c_type):
    return f"({a_type}, {b_type}, {c_type}) -> {c_type}"


def mma_sync(builder, a, b, c, a_type, b_type, c_type, mma_shape, *, tf32_enabled=False):
    """nvgpu.mma.sync: c + a * b over the warp's fragments; mma_shape [m, n, k]. The result has c's type."""
    mma_shape = matrix_shape(mma_shape, 3)
    text = (f"nvgpu.mma.sync({a}, {b}, {c}) mmaShape = [{', '.join(str(d) for d in mma_shape)}]"
            + (" tf32Enabled" if tf32_enabled else "") + f" : {_mma_types(a_type, b_type, c_type)}")
    return Value(builder.create(text), c_type)


def mma_sp_sync(builder, a, b, c, metadata, a_type, b_type, c_type, mma_shape, *, sparsity_selector=None, tf32_enabled=False):
    """nvgpu.mma.sp.sync: mma.sync with a 2:4 sparse `a` described by `metadata` (a vector<2xi16> SSA value)."""
    mma_shape = matrix_shape(mma_shape, 3)
    text = (f"nvgpu.mma.sp.sync({a}, {b}, {c}) metadata({metadata}) mmaShape = [{', '.join(str(d) for d in mma_shape)}]"
            + _optional("sparsitySelector", sparsity_selector, comma=False) + (" tf32Enabled" if tf32_enabled else "")
            + f" : {_mma_types(a_type, b_type, c_type)}")
    return Value(builder.create(text), c_type)


def warpgroup_generate_descriptor(builder, tensor, tensor_map, tensor_type, tensor_map_type, result_type):
    """nvgpu.warpgroup.generate.descriptor: the wgmma matrix descriptor of the shared memref `tensor` laid out by `tensor_map`."""
    name = builder.create(f"nvgpu.warpgroup.generate.descriptor {tensor}, {tensor_map} : {tensor_type}, {tensor_map_type} -> "
                          f"{result_type}")
    return Value(name, result_type)


def warpgroup_mma_init_accumulator(builder, result_type):
    """nvgpu.warpgroup.mma.init.accumulator: a zero accumulator of `result_type` (warpgroup_accumulator_type)."""
    name = builder.create(f"nvgpu.warpgroup.mma.init.accumulator -> {result_type}")
    return Value(name, result_type)


def warpgroup_mma(builder, descriptor_a, descriptor_b, c, a_type, b_type, c_type, *, wait_group=None, transpose_a=False,
                  transpose_b=False):
    """nvgpu.warpgroup.mma (wgmma): c + A * B with A, B given by their descriptors; the result has c's type."""
    text = (f"nvgpu.warpgroup.mma {descriptor_a}, {descriptor_b}, {c}" + _optional("waitGroup", wait_group, comma=False)
            + (" transposeA" if transpose_a else "") + (" transposeB" if transpose_b else "")
            + f" : {a_type}, {b_type}, {c_type} -> {c_type}")
    return Value(builder.create(text), c_type)


def warpgroup_mma_store(builder, d, dst, d_type, dst_type):
    """nvgpu.warpgroup.mma.store of the accumulator `d` into the memref `dst`."""
    return builder.create(f"nvgpu.warpgroup.mma.store {d}, {dst} : {d_type} to {dst_type}", results=0)


# --- mbarriers -------------------------------------------------------------------------------------------------------

def mbarrier_create(builder, barriers_type=None):
    """nvgpu.mbarrier.create: a group of mbarriers (mbarrier_group_type, one in workgroup memory by default)."""
    name = builder.create(f"nvgpu.mbarrier.create -> {barriers_type or mbarrier_group_type()}")
    return Value(name, barriers_type or mbarrier_group_type())


def mbarrier_init(builder, barriers, mbar_id, count, barriers_type, *, predicate=None):
    """nvgpu.mbarrier.init of barriers[mbar_id] for `count` arrivals (index SSA values)."""
    return builder.create(f"nvgpu.mbarrier.init {barriers}[{mbar_id}], {count}" + _optional("predicate", predicate)
                          + f" : {barriers_type}", results=0)


def mbarrier_arrive(builder, barriers, mbar_id, barriers_type):
    """nvgpu.mbarrier.arrive on barriers[mbar_id]; returns the !nvgpu.mbarrier.token of the phase."""
    name = builder.create(f"nvgpu.mbarrier.arrive {barriers}[{mbar_id}] : {barriers_type} -> {MBARRIER_TOKEN}")
    return Value(name, MBARRIER_TOKEN)


def mbarrier_arrive_nocomplete(builder, barriers, mbar_id, count, barriers_type):
    """nvgpu.mbarrier.arrive.nocomplete: `count` arrivals that cannot complete the phase; returns the token."""
    name = builder.create(f"nvgpu.mbarrier.arrive.nocomplete {barriers}[{mbar_id}], {count} : {barriers_type} -> "
                          f"{MBARRIER_TOKEN}")
    return Value(name, MBARRIER_TOKEN)


def mbarrier_arrive_expect_tx(builder, barriers, mbar_id, txcount, barriers_type, *, predicate=None):
    """nvgpu.mbarrier.arrive.expect_tx: arrive and expect `txcount` more bytes of transactions (TMA) on barriers[mbar_id]."""
    return builder.create(f"nvgpu.mbarrier.arrive.expect_tx {barriers}[{mbar_id}], {txcount}" + _optional("predicate", predicate)
                          + f" : {barriers_type}", results=0)


def mbarrier_get(builder, barriers, mbar_id, barriers_type, result_type=int32):
    """nvgpu.mbarrier.get: the shared-memory address (i32 / i64) of barriers[mbar_id]."""
    name = builder.create(f"nvgpu.mbarrier.get {barriers}[{mbar_id}] : {barriers_type} -> {result_type}")
    return Value(name, result_type)


def mbarrier_test_wait(builder, barriers, mbar_id, token, barriers_type):
    """nvgpu.mbarrier.test.wait: whether the phase of `token` on barriers[mbar_id] has completed (i1)."""
    name = builder.create(f"nvgpu.mbarrier.test.wait {barriers}[{mbar_id}], {token} : {barriers_type}, {MBARRIER_TOKEN}")
    return Value(name, int1)


def mbarrier_try_wait_parity(builder, barriers, mbar_id, phase_parity, ticks, barriers_type):
    """nvgpu.mbarrier.try_wait.parity: wait (in a loop, `ticks` per try) for the phase of parity `phase_parity` (i1)."""
    return builder.create(f"nvgpu.mbarrier.try_wait.parity {barriers}[{mbar_id}], {phase_parity}, {ticks} : {barriers_type}",
                          results=0)


# --- TMA ---------------------------------------------------------------------------------------------------------------

def tma_create_descriptor(builder, tensor, box_dimensions, tensor_type, result_type):
    """nvgpu.tma.create.descriptor of the unranked global memref `tensor` with box sizes `box_dimensions` (index SSA values)."""
    name = builder.create(f"nvgpu.tma.create.descriptor {tensor} box[{', '.join(box_dimensions)}] : {tensor_type} -> "
                          f"{result_type}")
    return Value(name, result_type)


def _tma_coordinates(descriptor, coordinates):
    prefix = "!nvgpu.tensormap.descriptor<tensor = "
    if descriptor.startswith(prefix):
        tile = asm.split_top_level(descriptor[len(prefix):-1])[0]
        rank = asm.rank(tile)
        if len(coordinates) != rank:
            raise ValueError(f"nvgpu.tma expected {rank} coordinates")


def tma_async_load(builder, descriptor, coordinates, barriers, mbar_id, dst, descriptor_type, barriers_type, dst_type, *,
                   multicast_mask=None, predicate=None):
    """nvgpu.tma.async.load of the box at `coordinates` into the shared memref `dst`, completing on barriers[mbar_id]."""
    coordinates = tuple(coordinates)
    _tma_coordinates(descriptor_type, coordinates)
    text = (f"nvgpu.tma.async.load {descriptor}[{', '.join(coordinates)}], {barriers}[{mbar_id}] to {dst}"
            + (f" multicast_mask = {multicast_mask}" if multicast_mask else "") + _optional("predicate", predicate)
            + f" : {descriptor_type}, {barriers_type} -> {dst_type}")
    return builder.create(text, results=0)


def tma_async_store(builder, src, descriptor, coordinates, src_type, descriptor_type, *, predicate=None):
    """nvgpu.tma.async.store of the shared memref `src` to the box at `coordinates`."""
    coordinates = tuple(coordinates)
    _tma_coordinates(descriptor_type, coordinates)
    return builder.create(f"nvgpu.tma.async.store {src} to {descriptor}[{', '.join(coordinates)}]" + _optional("predicate", predicate)
                          + f" : {src_type} -> {descriptor_type}", results=0)


def tma_fence_descriptor(builder, descriptor, descriptor_type):
    return builder.create(f"nvgpu.tma.fence.descriptor {descriptor} : {descriptor_type}", results=0)


def tma_prefetch_descriptor(builder, descriptor, descriptor_type, *, predicate=None):
    return builder.create(f"nvgpu.tma.prefetch.descriptor {descriptor}" + _optional("predicate", predicate)
                          + f" : {descriptor_type}", results=0)


# --- float conversions -------------------------------------------------------------------------------------------------

def _check_cast_scalability(src, dst):
    # NVGPU compares static extents only. LLVM asserts on a fixed/scalable cast.
    if asm.scalable_axes(src) != asm.scalable_axes(dst):
        raise TypeError("nvgpu float casts must preserve scalable dimensions")


def extf(builder, x, src, dst, *, rnd=None, relu=False):
    """Widen a scalar or vector using RN rounding, optionally clamping negative values."""
    _check_cast_scalability(src, dst)
    name = builder.create(f"nvgpu.extf {x}{_props([('rnd', rnd), ('relu', _bool(relu))])} : {src} to {dst}")
    return Value(name, dst)


def truncf(builder, x, src, dst, *, random_bits=None, rnd=None, sat=None, relu=False):
    """nvgpu.truncf: narrow the (vector of) float `x` from src to dst; random_bits: the i32 SSA value of stochastic rounding
    (rnd "rs"); sat: an NVVM saturation mode ("satfinite")."""
    _check_cast_scalability(src, dst)
    props = _props([("rnd", rnd), ("sat", sat), ("relu", _bool(relu))])
    name = builder.create(f"nvgpu.truncf {x}" + (f", {random_bits}" if random_bits is not None else "") + f"{props} : {src} to {dst}")
    return Value(name, dst)


def rcp(builder, x, ty, *, rounding=None, approx=False, ftz=False):
    """nvgpu.rcp: 1 / x elementwise on a vector of f32; rounding: an NVVM rounding mode, approx / ftz: rcp.approx(.ftz). The
    pinned MLIR verifies only approx with ftz and no rounding mode."""
    props = _props([("rounding", rounding), ("approx", _bool(approx)), ("ftz", _bool(ftz))])
    name = builder.create(f"nvgpu.rcp {x}{props} : {ty}")
    return Value(name, ty)
