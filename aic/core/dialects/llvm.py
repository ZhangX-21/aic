"""Builders for the LLVM dialect ops (third_party/llvm-project/mlir/include/mlir/Dialect/LLVMIR/LLVMOps.td), one per op, printed in
the op's assemblyFormat (the ops with a custom printer as LLVMDialect.cpp prints them). The intrinsics (llvm.intr.*,
LLVMIntrinsicOps.td) are in llvm_intrinsics.py.

Pass scalar types from aic.core.dtypes (e.g. int32) and LLVM types such as !llvm.ptr or !llvm.struct<(i32, f32)>. Operands
are SSA names, and (ssa, type) pairs where the format prints each operand's own type (branch operands, call arguments of
landingpad clauses). Successors are block labels ("^bb1"). Optional flags and attributes are keyword arguments left out of the
text when None / False: fastmath ("fast", "nnan, ninf"), overflow ("nsw", "nsw, nuw"), alignment, ordering ("monotonic", ...).
Names that are Python keywords or that the bindings prefix take the bindings' names: and_, or_, return_, mlir_constant, ...

func, mlir_global, mlir_alias and comdat carry a region: body(region_builder, *block_arguments) emits its ops and returns what
the terminator takes, as for linalg.generic; the builder writes the terminator (llvm.return).
"""

import re
import sys
from enum import StrEnum, auto

from ..dtypes import (
    bfloat16, check_integer_type, float16, float32, float64, float80, float128,
    index, int1, int32, int64,
)
from ..ir import asm
from ..ir.asm import string
from ..ir.builder import (
    BoundDialect, Value, check_operands, nested_region, operand_list, typed_results, unpack_operands,
)


EMIT_C_INTERFACE = "llvm.emit_c_interface"
DENORMAL_FPENV = "llvm.denormal_fpenv"
FTZ_F32 = ("#llvm.denormal_fpenv<default_output_mode = ieee, default_input_mode = ieee, "
           "float_output_mode = preservesign, float_input_mode = preservesign>")


def alignment_attr(alignment):
    """LLVM alignment attribute dictionary for an argument or buffer."""
    asm.check_alignment("llvm", alignment)
    return _attr_dict({"llvm.align": f"{alignment} : {int64}"}).strip()


class FastMathFlags(StrEnum):
    AFN = auto()


class SyncScope(StrEnum):
    BLOCK = auto()
    DEVICE = auto()


class AtomicOrdering(StrEnum):
    MONOTONIC = auto()
    ACQUIRE = auto()
    RELEASE = auto()
    ACQ_REL = auto()


class AtomicBinOp(StrEnum):
    ADD = auto()
    FADD = auto()
    XCHG = auto()
    UINC_WRAP = auto()


def on(builder):
    """This dialect bound to `builder`: llvm.on(builder).add(a, b) is llvm.add(builder, a, b)."""
    return BoundDialect(sys.modules[__name__], builder)


def _flag(keyword, value):
    return f" {keyword}<{value}>" if value else ""


def _fastmath(fastmath):
    return f" fastmath<{fastmath}>" if fastmath is not None else ""


def _attr_dict(attrs):
    return f" {{{', '.join(f'{k} = {v}' if v is not None else k for k, v in attrs.items())}}}" if attrs else ""


def _prop_dict(props):
    """The prop-dict of native properties: `<alignment = 4, nontemporal>` (unit properties by name, integers without type)."""
    entries = [k if v is True else f"{k} = {v}" for k, v in props.items() if v not in (None, False)]
    return f" <{', '.join(entries)}>" if entries else ""


def _successor(op, dest, operands):
    shown = operand_list(op, operands)
    return f"{dest}({shown})" if shown else dest


# --- integer arithmetic --------------------------------------------------------------------------------------------

_LLVM_FLOATS = (bfloat16, float16, float32, float64, float80, float128, "!llvm.ppc_fp128")


def _scalar_or_vector(name, ty):
    """Return the element type and vector dimension. None distinguishes scalars from vector<1xT>."""
    if asm.type_name(ty) != "vector":
        return ty.strip(), None
    dims, element = asm.shape_and_element(ty)
    dim = dims[0] if len(dims) == 1 else ""
    scalable = dim.startswith("[") and dim.endswith("]")
    width = dim[1:-1].strip() if scalable else dim
    count = int(width) if width.isdecimal() else 0
    if not count:
        raise TypeError(f"llvm.{name} requires a rank-one vector, got {ty}")
    return element, f"[{count}]" if scalable else str(count)


def _int_binary(builder, name, lhs, rhs, ty, overflow=None, exact=False, disjoint=False):
    prefix = " exact" if exact else " disjoint" if disjoint else ""
    return Value(builder.create(f"llvm.{name}{prefix} {lhs}, {rhs}{_flag('overflow', overflow)} : {ty}"), ty)


def add(builder, lhs, rhs, ty=int32, overflow=None):
    return _int_binary(builder, "add", lhs, rhs, ty, overflow)


def sub(builder, lhs, rhs, ty=int32, overflow=None):
    return _int_binary(builder, "sub", lhs, rhs, ty, overflow)


def mul(builder, lhs, rhs, ty=int32, overflow=None):
    return _int_binary(builder, "mul", lhs, rhs, ty, overflow)


def shl(builder, lhs, rhs, ty=int32, overflow=None):
    return _int_binary(builder, "shl", lhs, rhs, ty, overflow)


def udiv(builder, lhs, rhs, ty=int32, exact=False):
    return _int_binary(builder, "udiv", lhs, rhs, ty, exact=exact)


def sdiv(builder, lhs, rhs, ty=int32, exact=False):
    return _int_binary(builder, "sdiv", lhs, rhs, ty, exact=exact)


def lshr(builder, lhs, rhs, ty=int32, exact=False):
    return _int_binary(builder, "lshr", lhs, rhs, ty, exact=exact)


def ashr(builder, lhs, rhs, ty=int32, exact=False):
    return _int_binary(builder, "ashr", lhs, rhs, ty, exact=exact)


def urem(builder, lhs, rhs, ty=int32):
    return _int_binary(builder, "urem", lhs, rhs, ty)


def srem(builder, lhs, rhs, ty=int32):
    return _int_binary(builder, "srem", lhs, rhs, ty)


def and_(builder, lhs, rhs, ty=int32):
    return _int_binary(builder, "and", lhs, rhs, ty)


def or_(builder, lhs, rhs, ty=int32, disjoint=False):
    return _int_binary(builder, "or", lhs, rhs, ty, disjoint=disjoint)


def xor(builder, lhs, rhs, ty=int32):
    return _int_binary(builder, "xor", lhs, rhs, ty)


def icmp(builder, predicate, lhs, rhs, ty=int32):
    """llvm.icmp: predicate "eq" / "ne" / "slt" / "ult" / ...; the result is i1 (a vector of i1 for vector operands)."""
    return Value(builder.create(f'llvm.icmp "{predicate}" {lhs}, {rhs} : {ty}'), asm.mask_type(ty))


# --- floating-point arithmetic -------------------------------------------------------------------------------------

def _float_binary(builder, name, lhs, rhs, ty, fastmath):
    return Value(builder.create(f"llvm.{name} {lhs}, {rhs}{_fastmath(fastmath)} : {ty}"), ty)


def fadd(builder, lhs, rhs, ty=float32, fastmath=None):
    return _float_binary(builder, "fadd", lhs, rhs, ty, fastmath)


def fsub(builder, lhs, rhs, ty=float32, fastmath=None):
    return _float_binary(builder, "fsub", lhs, rhs, ty, fastmath)


def fmul(builder, lhs, rhs, ty=float32, fastmath=None):
    return _float_binary(builder, "fmul", lhs, rhs, ty, fastmath)


def fdiv(builder, lhs, rhs, ty=float32, fastmath=None):
    return _float_binary(builder, "fdiv", lhs, rhs, ty, fastmath)


def frem(builder, lhs, rhs, ty=float32, fastmath=None):
    return _float_binary(builder, "frem", lhs, rhs, ty, fastmath)


def fneg(builder, operand, ty=float32, fastmath=None):
    return Value(builder.create(f"llvm.fneg {operand}{_fastmath(fastmath)} : {ty}"), ty)


def fcmp(builder, predicate, lhs, rhs, ty=float32, fastmath=None):
    """llvm.fcmp: predicate "oeq" / "olt" / "une" / "uno" / ...; the result is i1."""
    name = builder.create(f'llvm.fcmp "{predicate}" {lhs}, {rhs}{_fastmath(fastmath)} : {ty}')
    return Value(name, asm.mask_type(ty))


def select(builder, condition, true_value, false_value, ty, condition_type=int1, fastmath=None):
    # MLIR accepts a vector mask on scalar values, but LLVM SelectInst asserts.
    if condition_type != int1:
        element, lanes = _scalar_or_vector("select", condition_type)
        if element != int1 or lanes != _scalar_or_vector("select", ty)[1]:
            raise TypeError("llvm.select requires a scalar i1 or one condition bit per lane")
    name = builder.create(f"llvm.select {condition}, {true_value}, {false_value}{_fastmath(fastmath)} : {condition_type}, {ty}")
    return Value(name, ty)


def freeze(builder, value, ty):
    """llvm.freeze: `value` with undef / poison replaced by an arbitrary fixed value."""
    return Value(builder.create(f"llvm.freeze {value} : {ty}"), ty)


# --- casts ---------------------------------------------------------------------------------------------------------

_CAST_KINDS = {
    "trunc": ("int", "int"), "zext": ("int", "int"), "sext": ("int", "int"),
    "fptrunc": ("float", "float"), "fpext": ("float", "float"),
    "fptosi": ("float", "int"), "fptoui": ("float", "int"),
    "sitofp": ("int", "float"), "uitofp": ("int", "float"),
    "ptrtoint": ("ptr", "int"), "ptrtoaddr": ("ptr", "int"),
    "inttoptr": ("int", "ptr"), "addrspacecast": ("ptr", "ptr"),
}


def _element_kind(name, element):
    """Return the element kind and its bit width, or address space for pointers."""
    if element in _LLVM_FLOATS:
        return "float", 128 if element == "!llvm.ppc_fp128" else asm.float_width(element)
    if element.startswith("i") and element != index:
        check_integer_type(element)
        return "int", int(element[1:])
    ptr = re.fullmatch(r"!llvm\.ptr(?:\s*<\s*([0-9]+)\s*>)?", element)
    if ptr:
        return "ptr", int(ptr[1] or 0)
    if name == "bitcast":
        byte = re.fullmatch(r"!llvm\.byte<([1-9][0-9]*)>", element)
        if byte:
            return "byte", int(byte[1])
    raise TypeError(f"llvm.{name} unsupported element type {element}")


def _bit_size(width, dim):
    """Keep scalable and fixed sizes distinct when repacking vector lanes."""
    return (dim is not None and dim.startswith("["), width * (int(dim.strip("[]")) if dim else 1))


def _require_cast(name, src, dst):
    a, lhs = _scalar_or_vector(name, src)
    b, rhs = _scalar_or_vector(name, dst)
    source, before = _element_kind(name, a)
    target, after = _element_kind(name, b)
    kinds = source, target
    op = f"llvm.{name} {src} to {dst}"
    if name == "bitcast":
        if "ptr" in kinds:
            # Byte/pointer sizes depend on the target data layout.
            if "byte" not in kinds and (kinds != ("ptr", "ptr") or before != after or lhs != rhs):
                raise TypeError(f"{op} requires pointers of the same shape and address space")
        elif _bit_size(before, lhs) != _bit_size(after, rhs):
            raise TypeError(f"{op} requires equal total bit widths")
        return
    if kinds != _CAST_KINDS[name]:
        raise TypeError(f"{op} expected {' to '.join(_CAST_KINDS[name])}")
    if lhs != rhs:
        raise TypeError(f"{op} requires the same scalar or vector shape")
    if name in ("trunc", "fptrunc") and before <= after:
        raise TypeError(f"{op} requires a narrower result")
    if name in ("sext", "zext", "fpext") and before >= after:
        raise TypeError(f"{op} requires a wider result")
    if name == "addrspacecast" and before == after:
        raise TypeError(f"{op} requires different address spaces")


def _cast(builder, name, arg, from_type, to_type, prefix="", suffix=""):
    _require_cast(name, from_type, to_type)
    return Value(builder.create(f"llvm.{name}{prefix} {arg}{suffix} : {from_type} to {to_type}"), to_type)


def trunc(builder, arg, from_type, to_type, overflow=None):
    return _cast(builder, "trunc", arg, from_type, to_type, suffix=_flag("overflow", overflow))


def zext(builder, arg, from_type, to_type, nneg=False):
    return _cast(builder, "zext", arg, from_type, to_type, prefix=" nneg" if nneg else "")


def sext(builder, arg, from_type, to_type):
    return _cast(builder, "sext", arg, from_type, to_type)


def fptrunc(builder, arg, from_type, to_type, fastmath=None):
    return _cast(builder, "fptrunc", arg, from_type, to_type, suffix=_fastmath(fastmath))


def fpext(builder, arg, from_type, to_type, fastmath=None):
    return _cast(builder, "fpext", arg, from_type, to_type, suffix=_fastmath(fastmath))


def fptosi(builder, arg, from_type, to_type):
    return _cast(builder, "fptosi", arg, from_type, to_type)


def fptoui(builder, arg, from_type, to_type):
    return _cast(builder, "fptoui", arg, from_type, to_type)


def sitofp(builder, arg, from_type, to_type):
    return _cast(builder, "sitofp", arg, from_type, to_type)


def uitofp(builder, arg, from_type, to_type, nneg=False):
    return _cast(builder, "uitofp", arg, from_type, to_type, prefix=" nneg" if nneg else "")


def bitcast(builder, arg, from_type, to_type):
    return _cast(builder, "bitcast", arg, from_type, to_type)


def addrspacecast(builder, arg, from_type, to_type):
    return _cast(builder, "addrspacecast", arg, from_type, to_type)


def ptrtoint(builder, arg, from_type="!llvm.ptr", to_type=int64):
    return _cast(builder, "ptrtoint", arg, from_type, to_type)


def ptrtoaddr(builder, arg, from_type="!llvm.ptr", to_type=int64):
    return _cast(builder, "ptrtoaddr", arg, from_type, to_type)


def inttoptr(builder, arg, from_type=int64, to_type="!llvm.ptr", dereferenceable=None):
    """llvm.inttoptr; dereferenceable: the attribute text after the keyword, `<bytes = 8>`."""
    suffix = f" dereferenceable{dereferenceable}" if dereferenceable else ""
    return _cast(builder, "inttoptr", arg, from_type, to_type, suffix=suffix)


# --- memory --------------------------------------------------------------------------------------------------------

def alloca(builder, array_size, elem_type, size_type=int64, result_type="!llvm.ptr", alignment=None, inalloca=False):
    """llvm.alloca: room for `array_size` elements of `elem_type` on the stack."""
    flag = " inalloca" if inalloca else ""
    asm.check_alignment("llvm", alignment)
    attrs = _attr_dict({"alignment": f"{alignment} : i64"} if alignment else {})
    name = builder.create(f"llvm.alloca{flag} {array_size} x {elem_type}{attrs} : ({size_type}) -> {result_type}")
    return Value(name, result_type)


def _atomic(ordering, syncscope):
    if not ordering:
        return ""
    scope = f" syncscope({string(syncscope)})" if syncscope else ""
    return f" atomic{scope} {ordering}"


def load(builder, addr, result_type, addr_type="!llvm.ptr", alignment=None, volatile=False, nontemporal=False, invariant=False,
         invariant_group=False, ordering=None, syncscope=None, dereferenceable=None, noundef=False, range_=None):
    """llvm.load; ordering (with syncscope) makes it atomic; dereferenceable / range_: the attribute text after the keyword
    (`<bytes = 8>`, `<i32, 0, 12>`)."""
    flag = "volatile " if volatile else ""
    options = "".join([" invariant" if invariant else "", " invariant_group" if invariant_group else "",
                       f" dereferenceable{dereferenceable}" if dereferenceable else "", " noundef" if noundef else "",
                       f" range{range_}" if range_ else ""])
    asm.check_alignment("llvm", alignment)
    props = _prop_dict({"alignment": alignment, "nontemporal": nontemporal})
    return Value(builder.create(f"llvm.load {flag}{addr}{_atomic(ordering, syncscope)}{options}{props} : {addr_type} -> {result_type}"), result_type)


def store(builder, value, addr, value_type, addr_type="!llvm.ptr", alignment=None, volatile=False, nontemporal=False,
          invariant_group=False, ordering=None, syncscope=None):
    flag = "volatile " if volatile else ""
    group = " invariant_group" if invariant_group else ""
    asm.check_alignment("llvm", alignment)
    props = _prop_dict({"alignment": alignment, "nontemporal": nontemporal})
    return builder.create(f"llvm.store {flag}{value}, {addr}{_atomic(ordering, syncscope)}{group}{props} : {value_type}, {addr_type}",
                          results=0)


def atomicrmw(builder, bin_op, ptr, val, ordering, val_type, ptr_type="!llvm.ptr", syncscope=None, alignment=None, volatile=False,
              ignore_denormal_mode=False):
    """llvm.atomicrmw: *ptr = bin_op(*ptr, val) atomically, returning the old value; bin_op: xchg / add / fadd / max / ..."""
    flags = ("volatile " if volatile else "") + ("ignore_denormal_mode " if ignore_denormal_mode else "")
    scope = f" syncscope({string(syncscope)})" if syncscope else ""
    asm.check_alignment("llvm", alignment)
    props = _prop_dict({"alignment": alignment})
    name = builder.create(f"llvm.atomicrmw {flags}{bin_op} {ptr}, {val}{scope} {ordering}{props} : {ptr_type}, {val_type}")
    return Value(name, val_type)


def cmpxchg(builder, ptr, cmp, val, success_ordering, failure_ordering, val_type, ptr_type="!llvm.ptr", syncscope=None,
            alignment=None, weak=False, volatile=False):
    """llvm.cmpxchg: the old value and whether it was replaced, as !llvm.struct<(val_type, i1)>."""
    flags = ("weak " if weak else "") + ("volatile " if volatile else "")
    scope = f" syncscope({string(syncscope)})" if syncscope else ""
    asm.check_alignment("llvm", alignment)
    props = _prop_dict({"alignment": alignment})
    name = builder.create(f"llvm.cmpxchg {flags}{ptr}, {cmp}, {val}{scope} {success_ordering} {failure_ordering}{props} : "
                          f"{ptr_type}, {val_type}")
    return Value(name, f"!llvm.struct<({val_type}, i1)>")


def fence(builder, ordering, syncscope=None):
    scope = f"syncscope({string(syncscope)}) " if syncscope else ""
    return builder.create(f"llvm.fence {scope}{ordering}", results=0)


def getelementptr(builder, base, indices, elem_type, base_type="!llvm.ptr", result_type="!llvm.ptr", no_wrap_flags=None):
    """llvm.getelementptr: `indices` are static ints and (ssa, type) pairs of dynamic indices; no_wrap_flags: "inbounds", ..."""
    flags = f"{no_wrap_flags} " if no_wrap_flags else ""
    indices = tuple(indices)
    dynamic = [i for i in indices if isinstance(i, tuple)]
    for i in indices:
        if not isinstance(i, (int, tuple)):
            raise TypeError("llvm.getelementptr requires static integers or typed SSA pairs")
    shown = ", ".join(i[0] if isinstance(i, tuple) else str(i) for i in indices)
    operand_types = ", ".join([base_type, *(t for _, t in dynamic)])
    return Value(builder.create(f"llvm.getelementptr {flags}{base}[{shown}] : ({operand_types}) -> {result_type}, {elem_type}"), result_type)


# --- aggregates and vectors ----------------------------------------------------------------------------------------

def _member_type(ty, position):
    """Resolve literal LLVM aggregates, leaving opaque named structs to MLIR."""
    for index_ in position:
        if type(index_) is not int or index_ < 0:
            raise ValueError("expected nonnegative aggregate indices")
        if ty.startswith("!llvm.array<"):
            count, ty = ty[12:-1].split("x", 1)
            if index_ >= int(count):
                raise ValueError("LLVM array index out of bounds")
            ty = ty.strip()
        elif ty.startswith("!llvm.struct<") and "(" in ty:
            fields = asm.split_top_level(ty[ty.index("(") + 1:ty.rindex(")")])
            if index_ >= len(fields):
                raise ValueError("LLVM struct index out of bounds")
            ty = fields[index_]
        elif ty.startswith("!llvm.struct<"):
            return None
        else:
            raise TypeError(f"expected LLVM aggregate, got {ty}")
    return ty


def extractvalue(builder, container, position, container_type):
    """llvm.extractvalue: the member at `position` (a list of ints) of a struct / array value."""
    position = list(position)
    ty = _member_type(container_type, position)
    name = builder.create(f"llvm.extractvalue {container}{position} : {container_type}")
    return Value(name, ty) if ty else name


def insertvalue(builder, container, value, position, container_type):
    position = list(position)
    return Value(builder.create(f"llvm.insertvalue {value}, {container}{position} : {container_type}"), container_type)


def _element_position(op, vector_type, position_type):
    if _scalar_or_vector(op, vector_type)[1] is None:
        raise TypeError(f"llvm.{op} requires a vector")
    if not re.fullmatch(r"i[1-9][0-9]*", position_type):
        raise TypeError(f"llvm.{op} requires a signless integer position")


def extractelement(builder, vector, position, vector_type, position_type=int32):
    _element_position("extractelement", vector_type, position_type)
    name = builder.create(f"llvm.extractelement {vector}[{position} : {position_type}] : {vector_type}")
    return Value(name, asm.element_type(vector_type))


def insertelement(builder, vector, value, position, vector_type, position_type=int32):
    _element_position("insertelement", vector_type, position_type)
    name = builder.create(f"llvm.insertelement {value}, {vector}[{position} : {position_type}] : {vector_type}")
    return Value(name, vector_type)


def shufflevector(builder, v1, v2, mask, v1_type):
    mask = list(mask)
    element, dim = _scalar_or_vector("shufflevector", v1_type)
    if dim is None or not mask:
        raise ValueError("llvm.shufflevector requires a vector and nonempty mask")
    limit = 2 * int(dim.strip("[]"))
    if any(type(i) is not int or not -1 <= i < limit for i in mask):
        raise ValueError("llvm.shufflevector mask must index the two inputs or select poison (-1)")
    if dim.startswith("[") and any(mask):
        raise ValueError("llvm.shufflevector scalable mask must be a zero splat")
    size = f"[{len(mask)}]" if dim.startswith("[") else str(len(mask))
    name = builder.create(f"llvm.shufflevector {v1}, {v2} {list(mask)} : {v1_type}")
    return Value(name, f"vector<{size}x{element}>")


# --- constants and symbols -----------------------------------------------------------------------------------------

def mlir_constant(builder, value, ty):
    """llvm.mlir.constant; value: the attribute text (`42 : i32`, `1.0 : f32`, `dense<...>`)."""
    return Value(builder.create(f"llvm.mlir.constant({value}) : {ty}"), ty)


def mlir_zero(builder, ty):
    name = builder.create(f"llvm.mlir.zero : {ty}")
    return Value(name, ty)


def mlir_undef(builder, ty):
    name = builder.create(f"llvm.mlir.undef : {ty}")
    return Value(name, ty)


def mlir_poison(builder, ty):
    name = builder.create(f"llvm.mlir.poison : {ty}")
    return Value(name, ty)


def mlir_none(builder):
    name = builder.create("llvm.mlir.none : token")
    return Value(name, "token")


def mlir_addressof(builder, global_name, result_type="!llvm.ptr"):
    """llvm.mlir.addressof: the address of the global / function @global_name."""
    name = builder.create(f"llvm.mlir.addressof @{global_name} : {result_type}")
    return Value(name, result_type)


def dso_local_equivalent(builder, function_name, result_type="!llvm.ptr"):
    name = builder.create(f"llvm.dso_local_equivalent @{function_name} : {result_type}")
    return Value(name, result_type)


def blockaddress(builder, function, tag_id, result_type="!llvm.ptr"):
    """llvm.blockaddress: the address of the block tagged llvm.blocktag <id = tag_id> in @function."""
    name = builder.create(f"llvm.blockaddress <function = @{function}, tag = <id = {tag_id}>> : {result_type}")
    return Value(name, result_type)


def blocktag(builder, tag_id):
    return builder.create(f"llvm.blocktag <id = {tag_id}>", results=0)


def mlir_metadata_as_value(builder, metadata):
    """llvm.mlir.metadata_as_value; metadata: the attribute text (#llvm.md_string<"...">, ...)."""
    name = builder.create(f"llvm.mlir.metadata_as_value {metadata}")
    return Value(name, "!llvm.metadata")


# --- calls ---------------------------------------------------------------------------------------------------------

def call(builder, callee, args, arg_types, result_types=(), callee_type="!llvm.ptr", cconv=None, tail_call_kind=None,
         var_callee_type=None, fastmath=None):
    """llvm.call: callee is "@name" or a function pointer SSA value; var_callee_type: the !llvm.func type of a vararg callee."""
    check_operands("llvm.call", args, arg_types)
    head = "".join(f"{x} " for x in (cconv, tail_call_kind) if x)
    vararg = f" vararg({var_callee_type})" if var_callee_type else ""
    attrs = _attr_dict({"fastmathFlags": f"#llvm.fastmath<{fastmath}>"} if fastmath is not None else {})
    indirect = "" if callee.startswith("@") else f"{callee_type}, "
    names = builder.create(f"llvm.call {head}{callee}({', '.join(args)}){vararg}{attrs} : {indirect}{asm.functional_type(arg_types, result_types)}",
                          results=len(result_types))
    return typed_results(names, result_types)


def call_intrinsic(builder, intrin, args, arg_types, result_types=(), fastmath=None):
    """llvm.call_intrinsic: a call of the LLVM intrinsic named `intrin` ("llvm.foo.bar") that has no llvm.intr op."""
    check_operands("llvm.call_intrinsic", args, arg_types)
    attrs = _attr_dict({"fastmathFlags": f"#llvm.fastmath<{fastmath}>"} if fastmath is not None else {})
    names = builder.create(f"llvm.call_intrinsic {string(intrin)}({', '.join(args)}){attrs} : {asm.functional_type(arg_types, result_types)}",
                          results=len(result_types))
    return typed_results(names, result_types)


def invoke(builder, callee, args, arg_types, normal_dest, unwind_dest, result_types=(), normal_operands=(), unwind_operands=(),
           callee_type="!llvm.ptr", cconv=None):
    """llvm.invoke: call `callee`, continuing at normal_dest, or at unwind_dest when it throws (operands: (ssa, type) pairs)."""
    check_operands("llvm.invoke", args, arg_types)
    head = f"{cconv} " if cconv else ""
    indirect = "" if callee.startswith("@") else f"{callee_type}, "
    normal = _successor("llvm.invoke", normal_dest, normal_operands)
    unwind = _successor("llvm.invoke", unwind_dest, unwind_operands)
    names = builder.create(f"llvm.invoke {head}{callee}({', '.join(args)}) to {normal} unwind {unwind} "
                           f": {indirect}{asm.functional_type(arg_types, result_types)}", results=len(result_types))
    return typed_results(names, result_types)


def landingpad(builder, result_type, clauses=(), cleanup=False):
    """llvm.landingpad: clauses are ("catch" | "filter", (ssa, type)) pairs."""
    clauses = tuple(clauses)
    unpack_operands("llvm.landingpad", (pair for _, pair in clauses))
    head = " cleanup" if cleanup else ""
    shown = "".join(f" ({kind} {v} : {t})" for kind, (v, t) in clauses)
    name = builder.create(f"llvm.landingpad{head}{shown} : {result_type}")
    return Value(name, result_type)


def inline_asm(builder, asm_string, constraints, operands=(), operand_types=(), result_type=None, has_side_effects=False,
               is_align_stack=False, tail_call_kind=None, convergent=False, asm_dialect=None, operand_attrs=None):
    """llvm.inline_asm: `asm_string` with the operand / result `constraints` ("=r,r"); result_type None for no result."""
    check_operands("llvm.inline_asm", operands, operand_types)
    options = "".join([" has_side_effects" if has_side_effects else "", " is_align_stack" if is_align_stack else "",
                       f" tail_call_kind = {tail_call_kind}" if tail_call_kind else "", " convergent" if convergent else "",
                       f" asm_dialect = {asm_dialect}" if asm_dialect else "", f" operand_attrs = {operand_attrs}" if operand_attrs else ""])
    results = [result_type] if result_type else []
    signature = f"({', '.join(operand_types)}) -> {result_type or '()'}"
    shown = f" {', '.join(operands)}" if operands else ""
    name = builder.create(f"llvm.inline_asm{options} {string(asm_string)}, {string(constraints)}{shown} : {signature}",
                          results=len(results))
    return Value(name, result_type) if result_type else name


# --- control flow --------------------------------------------------------------------------------------------------

def br(builder, dest, operands=(), loop_annotation=None):
    annotation = f" loop_annotation = {loop_annotation}" if loop_annotation else ""
    return builder.create(f"llvm.br {_successor('llvm.br', dest, operands)}{annotation}", results=0)


def cond_br(builder, condition, true_dest, false_dest, true_operands=(), false_operands=(), branch_weights=None):
    """llvm.cond_br; branch_weights: [true weight, false weight]."""
    weights = f" weights({_dense_i32(branch_weights)})" if branch_weights else ""
    return builder.create(f"llvm.cond_br {condition}{weights}, {_successor('llvm.cond_br', true_dest, true_operands)}, "
                          f"{_successor('llvm.cond_br', false_dest, false_operands)}", results=0)


def _dense_i32(values):
    """A DenseI32ArrayAttr as a custom format prints it: `[1, 99]`."""
    return f"[{', '.join(str(v) for v in values)}]"


def switch(builder, value, value_type, default_dest, cases=(), default_operands=(), branch_weights=None):
    """llvm.switch: cases are (case value, dest, operands) triples; branch_weights: the default's then each case's."""
    if _element_kind("switch", value_type)[0] != "int":
        raise TypeError(f"llvm.switch expected a scalar integer, got {value_type}")
    shown = ", ".join(f"{c}: {_successor('llvm.switch', dest, ops)}" for c, dest, ops in cases)
    weights = f" weights({_dense_i32(branch_weights)})" if branch_weights else ""
    default = _successor("llvm.switch", default_dest, default_operands)
    return builder.create(f"llvm.switch {value} : {value_type}, {default} [{shown}]{weights}", results=0)


def indirectbr(builder, addr, successors=(), addr_type="!llvm.ptr"):
    """llvm.indirectbr: jump to the block address `addr`, one of `successors` ((dest, operands) pairs)."""
    if _element_kind("indirectbr", addr_type)[0] != "ptr":
        raise TypeError(f"llvm.indirectbr expected a pointer, got {addr_type}")
    shown = ", ".join(_successor('llvm.indirectbr', dest, ops) for dest, ops in successors)
    return builder.create(f"llvm.indirectbr {addr} : {addr_type}, [{shown}]", results=0)


def return_(builder, value=None, ty=None):
    if value is None:
        if ty is not None:
            raise ValueError("llvm.return requires a value for a declared type")
        return builder.create("llvm.return", results=0)
    if ty is None:
        if not isinstance(value, Value):
            raise TypeError("llvm.return requires a type for a raw SSA name")
        ty = value.ty
    operand = operand_list("llvm.return", ((value, ty),))
    return builder.create(f"llvm.return {operand}", results=0)


def unreachable(builder):
    return builder.create("llvm.unreachable", results=0)


def resume(builder, value, ty):
    return builder.create(f"llvm.resume {value} : {ty}", results=0)


def va_arg(builder, arg, result_type, arg_type="!llvm.ptr"):
    name = builder.create(f"llvm.va_arg {arg} : ({arg_type}) -> {result_type}")
    return Value(name, result_type)


# --- module-level ops ----------------------------------------------------------------------------------------------

def _body_with_return(builder, body, argument_types, result_type):
    arguments, lines, values = nested_region(builder, body, argument_types=argument_types)
    check_operands("llvm.return", values, [] if result_type is None else [result_type])
    lines.append(f"  llvm.return {values[0]} : {result_type}" if values else "  llvm.return")
    return arguments, lines


def func(builder, sym_name, argument_types, result_type=None, body=None, linkage=None, cconv=None, var_arg=False, attrs=None):
    """llvm.func @sym_name; without `body` a declaration. body(region_builder, *arguments) returns the value to return (None for
    a void function); attrs: the `attributes {...}` entries {name: attribute text}."""
    head = "".join(f"{x} " for x in (linkage, cconv) if x)
    result = f" -> {result_type}" if result_type else ""
    attributes = f" attributes{_attr_dict(attrs)}" if attrs else ""
    vararg = ", ..." if var_arg and argument_types else "..." if var_arg else ""
    if body is None:
        return builder.create(f"llvm.func {head}@{sym_name}({', '.join(argument_types)}{vararg}){result}{attributes}", results=0)
    arguments, lines = _body_with_return(builder, body, argument_types, result_type)
    signature = ", ".join(f"{a}: {t}" for a, t in zip(arguments, argument_types, strict=True))
    return builder.create(f"llvm.func {head}@{sym_name}({signature}{vararg}){result}{attributes}", results=0, region=lines)


def _global_flags(visibility, thread_local, unnamed_addr):
    """The keywords printCommonGlobalAndAlias prints after the linkage; thread_local: True or a tls mode ("localexec", ...)."""
    tls = "" if not thread_local else "thread_local " if thread_local is True else f"thread_local({thread_local}) "
    return "".join([f"{visibility} " if visibility else "", tls, f"{unnamed_addr} " if unnamed_addr else ""])


def mlir_global(builder, sym_name, global_type, value=None, linkage="external", constant=False, body=None, alignment=None,
                addr_space=0, section=None, dso_local=False, thread_local=False, unnamed_addr=None, visibility=None, comdat=None):
    """llvm.mlir.global @sym_name: initialized by the attribute text `value` (`42 : i32`, a string), or by body(region_builder)
    returning the value, or neither (an external declaration)."""
    flags = _global_flags(visibility, thread_local, unnamed_addr) + ("constant " if constant else "")
    init = value if value is not None else ""
    comdat_text = f" comdat({comdat})" if comdat else ""
    attrs = {"addr_space": f"{addr_space} : i32"}
    asm.check_alignment("llvm", alignment)
    if alignment:
        attrs["alignment"] = f"{alignment} : i64"
    if dso_local:
        attrs["dso_local"] = None
    if section:
        attrs["section"] = string(section)
    head = f"llvm.mlir.global {linkage} {flags}@{sym_name}({init}){comdat_text}{_attr_dict(attrs)}"
    if value is not None and value.startswith('"'):
        return builder.create(head, results=0)
    if body is None:
        return builder.create(f"{head} : {global_type}", results=0)
    _, lines = _body_with_return(builder, body, (), global_type)
    return builder.create(f"{head} : {global_type}", results=0, region=lines)


def mlir_alias(builder, sym_name, alias_type, body, linkage="external", dso_local=False, thread_local=False, unnamed_addr=None,
               visibility=None, pointer_type="!llvm.ptr"):
    """llvm.mlir.alias @sym_name of `alias_type`: another name for the address (of `pointer_type`) body(region_builder) returns."""
    flags = _global_flags(visibility, thread_local, unnamed_addr)
    attrs = _attr_dict({"dso_local": None} if dso_local else {})
    _, lines = _body_with_return(builder, body, (), pointer_type)
    return builder.create(f"llvm.mlir.alias {linkage} {flags}@{sym_name}{attrs} : {alias_type}", results=0, region=lines)


def mlir_ifunc(builder, sym_name, ifunc_type, resolver, resolver_type="!llvm.ptr", linkage="external", dso_local=False,
               address_space=None):
    """llvm.mlir.ifunc @sym_name: a function of !llvm.func type `ifunc_type` chosen at load time by the function @resolver."""
    options = ", ".join(x for x in ("dso_local" if dso_local else "", f"addr_space = {address_space}" if address_space else "") if x)
    return builder.create(f"llvm.mlir.ifunc {linkage} @{sym_name} : {ifunc_type}, {resolver_type} @{resolver}"
                          f"{' ' + options if options else ''}", results=0)


def mlir_global_ctors(builder, ctors, priorities, data=None):
    """llvm.mlir.global_ctors: the functions @ctors run before main, with their priorities (data: #llvm.zero per entry)."""
    if data is None:
        data = ["#llvm.zero"] * len(ctors)
    if not len(ctors) == len(priorities) == len(data):
        raise ValueError("llvm.mlir.global_ctors requires one priority and data entry per function")
    return builder.create(f"llvm.mlir.global_ctors ctors = [{', '.join('@' + c for c in ctors)}], priorities = "
                          f"[{', '.join(f'{p} : i32' for p in priorities)}], data = [{', '.join(data)}]", results=0)


def mlir_global_dtors(builder, dtors, priorities, data=None):
    if data is None:
        data = ["#llvm.zero"] * len(dtors)
    if not len(dtors) == len(priorities) == len(data):
        raise ValueError("llvm.mlir.global_dtors requires one priority and data entry per function")
    return builder.create(f"llvm.mlir.global_dtors dtors = [{', '.join('@' + c for c in dtors)}], priorities = "
                          f"[{', '.join(f'{p} : i32' for p in priorities)}], data = [{', '.join(data)}]", results=0)


def comdat(builder, sym_name, selectors):
    """llvm.comdat @sym_name holding one llvm.comdat_selector per (name, kind) in `selectors` (kind: any / exactmatch / ...)."""
    lines = [f"  llvm.comdat_selector @{name} {kind}" for name, kind in selectors]
    return builder.create(f"llvm.comdat @{sym_name}", results=0, region=lines)


def comdat_selector(builder, sym_name, kind):
    return builder.create(f"llvm.comdat_selector @{sym_name} {kind}", results=0)


def linker_options(builder, options):
    return builder.create(f"llvm.linker_options [{', '.join(string(o) for o in options)}]", results=0)


def module_flags(builder, flags):
    """llvm.module_flags; flags: attribute texts (#llvm.mlir.module_flag<error, "wchar_size", 4 : i32>)."""
    return builder.create(f"llvm.module_flags [{', '.join(flags)}]", results=0)


def named_metadata(builder, metadata_name, nodes):
    """llvm.named_metadata; nodes: attribute texts (#llvm.md_node<...>)."""
    return builder.create(f"llvm.named_metadata {string(metadata_name)} [{', '.join(nodes)}]", results=0)
