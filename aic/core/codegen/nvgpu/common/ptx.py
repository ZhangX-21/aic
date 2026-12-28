"""Inline PTX operations and post-lowering kernel parameter and launch directives."""

import re
from collections import Counter

from aic.core.codegen.dtypes import float32, int1, int8, int32, int64, llvm_struct
from aic.core.dialects import arith, llvm
from aic.core.ir.builder import Value


# PTX instruction suffix and inline assembly register constraint.
_REG = {int32: ("b32", "r"), int64: ("b64", "l"), float32: ("b32", "f")}
# Each peer transfer is one 16-byte instruction. LLVM atomic loads/stores are scalar.
_TRANSFER = {32: (4, int32), 64: (2, int64)}


def _registers(start, count):
    if count == 1:
        return f"${start}"
    return "{" + ", ".join(f"${i}" for i in range(start, start + count)) + "}"


class PtxMixin:
    """Emit inline PTX through the kernel builder's LLVM and pointer helpers."""

    def asm(self, text, constraints, args=(), types=(), result=None):
        """Emit side-effecting inline PTX and return its optional result."""
        return llvm.inline_asm(self, text.replace("\n", " "), constraints, args, types, result, has_side_effects=True)

    def store_cluster_f32x4(self, address, values, barrier):
        """Publish four FP32 values and complete 16 bytes on the remote cluster barrier."""
        self.asm("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [$0], {$1, $2, $3, $4}, [$5];",
                 "r,f,f,f,f,r", [address, *values, barrier], [int32] + [float32] * 4 + [int32])

    def reduce_max_f32(self, address, value):
        """Use signed max for non-negative values and unsigned min for negative values."""
        bits = arith.bitcast(self, value, float32, int32)
        self.asm("{ .reg .pred p; setp.ge.f32 p, $1, 0f00000000; @p red.max.s32 [$0], $2; @!p red.min.u32 [$0], $2; }",
                 "l,f,r,~{memory}", [address, value, bits], [int64, float32, int32])

    def _asm_load(self, text, constraints, args, types, ty, count):
        """PTX vector loads return one LLVM struct containing the individual registers."""
        if count == 1:
            return self.asm(text, constraints, args, types, ty)
        result_ty = llvm_struct(ty, count=count)
        value = self.asm(text, constraints, args, types, result_ty)
        return [Value(llvm.extractvalue(self, value, [i], result_ty), ty) for i in range(count)]

    def load_relaxed_sys(self, pointer, bits=32):
        count, ty = _TRANSFER[bits]
        suffix, reg = _REG[ty]
        text = f"ld.relaxed.sys.global.v{count}.{suffix} {_registers(0, count)}, [${count}];"
        return self._asm_load(text, f"={reg}," * count + "l,~{memory}", [self.ptr_to_i64(pointer)], [int64], ty, count)

    def store_relaxed_sys(self, pointer, values, bits=32):
        count, ty = _TRANSFER[bits]
        suffix, reg = _REG[ty]
        text = f"st.relaxed.sys.global.v{count}.{suffix} [$0], {_registers(1, count)};"
        self.asm(text, "l," + f"{reg}," * count + "~{memory}", [self.ptr_to_i64(pointer), *values], [int64] + [ty] * count)

    def opaque(self, value, ty=int32):
        """Hide a value from LLVM so it cannot fold a guard or merge its uses."""
        suffix, reg = _REG[ty]
        return self.asm(f"mov.{suffix} $0, $1;", f"={reg},{reg}", [value], [ty], ty)

    def ld_if(self, condition, pointer, ty=int32, default=None, count=1, cache=None):
        """Load one, two or four values without branching. A false predicate returns the default.
        None emits an unconditional load. An int8 memory operand uses ld.u8 and zero-extends to an int32 register.
        """
        if ty == int8:
            ty, suffix, reg = int32, "u8", "r"
        else:
            suffix, reg = _REG[ty]
        op = "ld.global" + (f".{cache}" if cache else "")
        vec = "" if count == 1 else f".v{count}"
        text = f"{op}{vec}.{suffix} {_registers(0, count)}, [${count}];"
        args = [self.ptr_to_i64(pointer)]
        types = [int64]
        constraints = [f"={reg}"] * count + ["l"]
        if condition is not None:
            if default is None:
                default = self.f32(0.0) if ty == float32 else self.const(0, ty)
            text = f"@${count + 1} {text}"
            # Tie each default input to the output register it initializes.
            constraints += ["b", *map(str, range(count))]
            args += [condition] + [default] * count
            types += [int1] + [ty] * count
        return self._asm_load(text, ",".join(constraints), args, types, ty, count)

    def st_if(self, condition, value, pointer, ty=float32):
        """Emit one predicated global store, keeping address arithmetic outside branches."""
        suffix, reg = _REG[ty]
        values = list(value) if isinstance(value, (list, tuple)) else [value]
        count = len(values)
        vec = "" if count == 1 else f".v{count}"
        text = f"@${count + 1} st.global{vec}.{suffix} [$0], {_registers(1, count)};"
        self.asm(text, ",".join(["l"] + [reg] * count + ["b"]),
                 [self.ptr_to_i64(pointer), *values, condition], [int64] + [ty] * count + [int1])


_ENTRY = re.compile(r"^\.visible \.entry ([\w$]+)\(.*?^}", re.M | re.S)


def tensor_map_param(ptx, idx, size, *, name=None):
    """The kernel declares parameter `idx` as an opaque pointer (the MLIR gpu.func cannot express a by-value block). Rewrite its PTX declaration as a
    `size` byte, 64 byte aligned block and replace the load of the pointer by the generic address of the block (cvta.param)."""
    entries = [m for m in _ENTRY.finditer(ptx) if name is None or m[1] == name]
    if len(entries) != 1:
        raise RuntimeError(f"tensor map parameter {idx} requires one matching entry for {name!r}")
    entry, = entries
    pname = f"{entry[1]}_param_{idx}"
    symbol = re.escape(pname)
    body, n1 = re.subn(rf"\.param \.u64 \.ptr[^\n]*? {symbol}\b", f".param .align 64 .b8 {pname}[{size}]", entry[0])
    body, n2 = re.subn(rf"ld\.param(?:::entry)?\.b64\s+(%rd\d+), \[{symbol}\];",
                      lambda m: f"mov.u64 \t{m.group(1)}, {pname};\n\tcvta.param.u64 \t{m.group(1)}, {m.group(1)};", body)
    if n1 != 1 or n2 < 1:
        raise RuntimeError(f"tensor map parameter {pname}: declaration rewritten {n1} times, {n2} loads")
    return ptx[:entry.start()] + body + ptx[entry.end():]


# LLVM's NVPTX backend does not lower nontemporal to these cache modifiers.
# Only recognize the plain loads and single-definition address chains emitted
# for elementwise memrefs. Unknown forms keep the toolchain's original opcode.
_DEFINITION = re.compile(r"^\s*(?:@!?%p\d+\s+)?[\w.:]+\s+(%rd\d+),", re.M)
_PARAM = re.compile(r"ld\.param(?:::entry)?\.b64\s+(%rd\d+), \[([\w$]+)];")
_ADDRESS = re.compile(r"(?:cvta\.to\.global\.u64|add\.[su]64)\s+(%rd\d+), (%rd\d+)(?:, (%rd\d+|\d+))?;")
_LOAD = re.compile(r"ld\.global\.((?:v[24]\.)?[bsuf](?:8|16|32|64))\s+[^;]+, \[(%rd\d+)(?:[+-]\d+)?];")


def _hint_loads(entry, params):
    """Only follow addresses derived from a selected parameter in this entry."""
    writes = Counter(_DEFINITION.findall(entry))
    pointers = {}
    lines = entry.splitlines(keepends=True)
    for i, line in enumerate(lines):
        op = line.strip()
        if match := _PARAM.fullmatch(op):
            dst, name = match.groups()
            if writes[dst] == 1:
                pointers[dst] = name
        elif match := _ADDRESS.fullmatch(op):
            dst, a, b = match.groups()
            if writes[dst] == 1 and (a in pointers) != (b in pointers):
                pointers[dst] = pointers[a if a in pointers else b]
        elif match := _LOAD.fullmatch(op):
            if pointers.get(match[2]) in params:
                lines[i] = line.replace("ld.global.", "ld.global.L1::no_allocate.L2::256B.", 1)
    return "".join(lines)


def finalize_kernels(ptx, specs):
    """Apply required tensor-map ABI changes and optional per-input cache hints."""
    hints = {}
    for spec in specs:
        if getattr(spec, "tensor_maps", None):
            ptx = spec.tensor_maps.patch(ptx, spec.name, len(spec.arrays))
        plan = getattr(spec, "elementwise_plan", None)
        if plan and plan.streaming_params:
            hints[spec.name] = {f"{spec.name}_param_{i}" for i in plan.streaming_params}
    if not hints:
        return ptx

    def finalize(match):
        params = hints.get(match[1])
        return _hint_loads(match[0], params) if params else match[0]

    return _ENTRY.sub(finalize, ptx)
