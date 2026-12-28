"""Shared Linalg statements, access maps and scalar bodies for Direct and Poly."""

import re
from dataclasses import dataclass, field

from mlir import ir

from aic.core import dtypes
from aic.core.codegen.dtypes import memref_type
from aic.core.errors import LinalgUnsupported
from aic.core.ir import asm
from aic.core.ir.builder import op_lines


@dataclass
class Array:
    name: str            # unique array name, e.g. A3
    shape: list
    ssa: str = None      # MLIR memref name once resolved (arg or alloc)
    is_arg: bool = False
    dtype: str = dtypes.float32   # MLIR element type (f32, bf16, f16, i32, ...); code that only knows f32 must check it (see `plain_f32`)
    strides: list = None  # element strides of a function argument that is a strided view; None = dense row-major
    align: int = 16      # guaranteed byte alignment of the base address (function arguments: set by the caller of GpuProgram)
    alias_of: "Array" = None   # a reshape (tensor.collapse_shape / expand_shape) of a dense array: the same buffer under another shape
    pinned: bool = False       # member of an alias group: must stay materialized (the fusions below track producers and readers by array
                               # identity and cannot see a read through the other name)

    def storage_root(self):
        """Reshape views share storage with their original array."""
        root = self
        while root.alias_of is not None:
            root = root.alias_of
        return root

    def mr(self):
        """MLIR memref type of this array (static shape, static strides, zero offset: the caller passes the view's own data pointer)."""
        return memref_type(self.shape, self.dtype, strides=self.strides)

    def elem_bytes(self):
        return _ELEM_BYTES[self.dtype]

    def plain_f32(self):
        """True when this is the dense float32 array every pre-16-bit code path assumes."""
        return self.dtype == dtypes.float32 and self.strides is None


@dataclass
class Operand:
    array: Array = None  # None for scalar operands
    scalar_ssa: str = None
    dims: list = field(default_factory=list)  # one entry per result expr: int dim or ("c", k)
    off: list = None     # optional constant added to each result expr (a slice of a larger array, see statement_lowering.resolve_views)

    def offset(self, p):
        return self.off[p] if self.off else 0


@dataclass
class Stmt:
    name: str
    ndim: int
    bounds: list
    iters: list
    ins: list
    out: Operand
    out_read: bool
    body: list           # list of (result_name_or_None, generic-form text, operand names)
    yield_name: str
    in_args: list        # block arg names for ins
    out_arg: str
    captures: tuple[Array, ...] = ()  # non-affine tensor.extract reads in the scalar body
    index_axes: dict[str, int] = field(default_factory=dict)  # linalg.index result to iterator
    float_predicates: dict[str, int] = field(default_factory=dict)
    nondefault_arith: set[str] = field(default_factory=set)  # results with non-default arithmetic flags
    fastmath_flags: dict[str, str] = field(default_factory=dict)
    integer_predicates: dict[str, int] = field(default_factory=dict)
    bitcast_types: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class ComputeGroup:
    """Compile-time membership only. No MLIR handles or kernel launch state."""
    kind: str
    origin: str
    stmts: tuple[Stmt, ...]
    outputs: tuple[Array, ...]
    members: tuple[tuple[str, str], ...] = ()  # (kind, origin) from a verified selection
    children: tuple["ComputeGroup", ...] = ()  # original operator boundaries, sharing the flat statements
    attrs: tuple[tuple[str, str], ...] = ()

    def attr(self, name, default=None):
        return dict(self.attrs).get(name, default)


@dataclass
class Program:
    func_args: list      # [(name, memref type text)]
    arrays: list
    consts: list         # generic-form text lines emitted at function top
    stmts: list
    copies: list[tuple[Array, str]]  # source array and destination function argument name
    arg_info: list = field(default_factory=list)   # per function argument: (element type text, strides or None for dense)
    float_constants: dict[str, tuple[str, float]] = field(default_factory=dict)
    groups: list[ComputeGroup] = field(default_factory=list)
    index_constants: dict[str, int] = field(default_factory=dict)
    integer_constants: dict[str, tuple[str, int]] = field(default_factory=dict)
    arg_shapes: list[tuple[int, ...]] = field(default_factory=list)

    def argument_indices(self) -> dict[str, int]:
        """Map the current function signature to its ordered buffer positions."""
        return {name: i for i, (name, _) in enumerate(self.func_args)}

    def discard_stale_groups(self):
        """A replaced or removed member invalidates the original semantic boundary."""
        if self.groups:
            live = {id(st) for st in self.stmts}
            self.groups[:] = [g for g in self.groups if all(id(st) in live for st in g.stmts)]


_ELEM_BYTES = {
    dtypes.float32: 4, dtypes.bfloat16: 2, dtypes.float16: 2, dtypes.float8_e4m3fn: 1,
    dtypes.int8: 1, dtypes.int1: 1, dtypes.int16: 2, dtypes.int32: 4, dtypes.int64: 8,
}
_GENERIC_RE = re.compile(r'^(?P<res>%\S+ = )?"(?P<op>[^"]+)"\((?P<ops>[^)]*)\)(?P<rest>.*)$', re.S)


def _memref_info(ty):
    """(element type text, strides or None) of a function-argument memref type; None means dense row-major."""
    mt = ir.MemRefType(ty)
    strides, off = mt.get_strides_and_offset()
    dense, acc = [], 1
    for d in reversed(list(mt.shape)):
        dense.append(acc)
        acc *= d
    dense.reverse()
    if off != 0:
        raise LinalgUnsupported("memref argument with a non-zero offset (pass the view's data pointer instead)")
    return str(mt.element_type), (None if list(strides) == dense else [int(x) for x in strides])


def _parse_map(m):
    s = str(m).strip()
    if s.startswith("affine_map<"):
        s = s[len("affine_map<"):-1]
    lhs, rhs = s.split("->")
    ndim = len([x for x in lhs.strip()[1:-1].split(",") if x.strip()])
    res = rhs.strip()[1:-1]
    out = []
    for tok in [t.strip() for t in res.split(",") if t.strip()]:
        if re.fullmatch(r"d\d+", tok):
            out.append(int(tok[1:]))
        elif re.fullmatch(r"\d+", tok):
            out.append(("c", int(tok)))
        else:
            raise LinalgUnsupported(f"affine expr {tok}")
    return ndim, out


def _generic_form(op):
    operation = op.operation
    annotations = [a for a in operation.attributes if "." in a]
    if annotations:
        operation = operation.clone(ip=False)
        for name in annotations:
            del operation.attributes[name]
    text = operation.get_asm(print_generic_op_form=True).strip()
    m = _GENERIC_RE.match(text.splitlines()[0] if "\n" not in text else text)
    if not m:
        raise LinalgUnsupported(f"cannot print {op.operation.name}")
    return m.group("op"), m.group("rest").strip()


def _statements(block, prog, arr_of):
    """Visit the body in place, binding yielded arrays before visiting the next user."""
    for op in block.operations:
        if op.operation.name != "aic.compute":
            yield op
            continue
        start = len(prog.stmts)
        body = op.regions[0].blocks[0]
        for inner in body.operations:
            if inner.operation.name == "aic.yield":
                outputs = tuple(arr_of[v] for v in inner.operands)
                arr_of.update(zip(op.results, outputs, strict=True))
                attrs = tuple((key[4:], ir.StringAttr(op.attributes[key]).value) for key in op.attributes
                              if key.startswith("aic.") and isinstance(op.attributes[key], ir.StringAttr))
                prog.groups.append(ComputeGroup(
                    ir.StringAttr(op.attributes["op_kind"]).value,
                    ir.StringAttr(op.attributes["origin"]).value,
                    tuple(prog.stmts[start:]), outputs,
                    attrs=attrs,
                ))
            else:
                yield inner


def extract(mod) -> Program:
    """Read generalized Linalg operations and their destination-passing ABI without scheduling."""
    func = mod.body.operations[0]
    block = func.regions[0].blocks[0]
    prog = Program([], [], [], [], [])
    names = {}      # ir.Value -> ssa name (scalars / consts)
    arr_of = {}     # ir.Value (tensor) -> Array

    arg_info = {}   # func-arg ssa -> (dtype, strides or None)
    for i, a in enumerate(block.arguments):
        names[a] = f"%a{i}"
        prog.func_args.append((names[a], str(a.type)))
        arg_info[names[a]] = _memref_info(a.type)
        prog.arg_shapes.append(tuple(ir.MemRefType(a.type).shape))
        prog.arg_info.append(arg_info[names[a]])

    def new_array(shape, ssa=None, is_arg=False, dtype=dtypes.float32, strides=None):
        arr = Array(f"A{len(prog.arrays)}", list(shape), ssa, is_arg, dtype, strides)
        prog.arrays.append(arr)
        return arr

    sid = 0
    for op in _statements(block, prog, arr_of):
        n = op.operation.name
        if n == "arith.constant":
            nm = f"%k{len(prog.consts)}"
            name, rest = _generic_form(op)
            prog.consts.extend(op_lines([nm], asm.generic_op(name, [], rest)))
            attr = op.attributes["value"]
            if isinstance(attr, ir.FloatAttr):
                prog.float_constants[nm] = str(attr.type), ir.FloatAttr(attr).value
            elif isinstance(attr, ir.IntegerAttr) and isinstance(attr.type, ir.IndexType):
                prog.index_constants[nm] = attr.value
            elif isinstance(attr, ir.IntegerAttr):
                prog.integer_constants[nm] = str(attr.type), attr.value
            names[op.results[0]] = nm
        elif n == "bufferization.to_tensor":
            src = op.operands[0]
            t = ir.RankedTensorType(op.results[0].type)
            dt, strides = arg_info[names[src]]
            arr_of[op.results[0]] = new_array(t.shape, names[src], True, dt, strides)
        elif n == "tensor.empty":
            t = ir.RankedTensorType(op.results[0].type)
            arr_of[op.results[0]] = new_array(t.shape, dtype=str(t.element_type))
        elif n == "tensor.extract_slice":     # a view of another array, no statement writes it (the matchers look through it)
            t = ir.RankedTensorType(op.results[0].type)
            arr = new_array(t.shape, dtype=str(t.element_type))
            arr.view = (arr_of[op.operands[0]], [int(x) for x in ir.DenseI64ArrayAttr(op.attributes["static_offsets"])])
            arr_of[op.results[0]] = arr
        elif n in ("tensor.collapse_shape", "tensor.expand_shape"):
            # a reshape of a dense row-major array: no statement, no copy. The result is another Array over the same buffer
            # (GpuProgram maps it to the buffer of its root); its readers index it with its own shape.
            t = ir.RankedTensorType(op.results[0].type)
            src = arr_of[op.operands[0]]
            if getattr(src, "view", None):
                # x[:, :n].view(a, b, c): the rows of a slice are not dense, so it is not "the same buffer under another shape"
                raise LinalgUnsupported("reshape of a slice view")
            root = src.storage_root()
            if root.strides is not None:
                raise LinalgUnsupported("reshape of a strided argument")
            arr = new_array(t.shape, dtype=str(t.element_type))
            arr.alias_of = src
            arr.pinned = src.pinned = root.pinned = True
            arr_of[op.results[0]] = arr
        elif n == "linalg.generic":
            prog.stmts.append(_extract_generic(op, sid, arr_of, names))
            sid += 1
        elif n == "bufferization.materialize_in_destination":
            src, dst = op.operands[0], op.operands[1]
            arr = arr_of[src]
            if arr.is_arg or arr.ssa is not None or arr.alias_of is not None:
                prog.copies.append((arr, names[dst]))
            else:
                arr.ssa, arr.is_arg = names[dst], True
                arr.dtype, arr.strides = arg_info[names[dst]]       # a result array is the caller's buffer: its element type and layout
        elif n in ("func.return",):
            pass
        else:
            raise LinalgUnsupported(n)
    return prog


def _extract_generic(op, sid, arr_of, names):
    maps = [_parse_map(ir.AffineMapAttr(a).value) for a in op.attributes["indexing_maps"]]
    iters = ["reduction" if "reduction" in str(a) else "parallel"
             for a in op.attributes["iterator_types"]]
    ndim = len(iters)
    n_outs = len(op.results)
    operands = list(op.operands)
    n_ins = len(operands) - n_outs
    if n_outs != 1:
        raise LinalgUnsupported("multi-result generic")
    blk = op.regions[0].blocks[0]
    barg = list(blk.arguments)
    local = {}
    for i, a in enumerate(barg):
        local[a] = f"%s{sid}_arg{i}"

    def mk(v, m):
        _, dims = m
        if str(v.type).startswith("tensor<"):
            return Operand(array=arr_of[v], dims=dims)
        return Operand(scalar_ssa=names[v], dims=dims)

    ins = [mk(operands[i], maps[i]) for i in range(n_ins)]
    out = mk(operands[n_ins], maps[n_ins])
    arr_of[op.results[0]] = out.array  # in-place update of the outs buffer

    bounds = [None] * ndim
    for opd in ins + [out]:
        if opd.array is None:
            continue
        for p, d in enumerate(opd.dims):
            if isinstance(d, int) and bounds[d] is None:
                bounds[d] = opd.array.shape[p]
    if any(b is None for b in bounds):
        raise LinalgUnsupported("cannot infer loop bounds")

    body, yield_name = [], None
    captures = {}
    index_axes = {}
    float_predicates = {}
    integer_predicates = {}
    bitcast_types = {}
    nondefault_arith = set()
    fastmath_flags = {}
    for bop in blk.operations:
        if bop.operation.name == "linalg.yield":
            yield_name = _val(bop.operands[0], local, names)
            continue
        name, rest = _generic_form(bop)
        if name == "tensor.extract":
            source = bop.operands[0]
            if source not in arr_of:
                raise LinalgUnsupported("unknown captured tensor")
            array = arr_of[source]
            captures[array.name] = array
            local[source] = f"%{array.name}"
        opnds = [_val(v, local, names) for v in bop.operands]
        res = f"%s{sid}_v{len(body)}"
        # Inspect inherent properties by key. Discardable metadata can contain
        # identical attribute spellings and must not mask a non-default flag.
        attrs = bop.attributes
        if (("fastmath" in attrs and str(attrs["fastmath"]) != "#arith.fastmath<none>")
                or ("overflowFlags" in attrs and str(attrs["overflowFlags"]) != "#arith.overflow<none>")
                or "roundingmode" in attrs or "nneg" in attrs):
            nondefault_arith.add(res)
            if "fastmath" in attrs and not any(k in attrs for k in ("overflowFlags", "roundingmode", "nneg")):
                fastmath_flags[res] = str(attrs["fastmath"])
        if name == "arith.cmpi":
            integer_predicates[res] = ir.IntegerAttr(attrs["predicate"]).value
        if name == "arith.bitcast":
            bitcast_types[res] = (str(bop.operands[0].type), str(bop.results[0].type))
        if name == "arith.cmpf":
            float_predicates[res] = ir.IntegerAttr(bop.attributes["predicate"]).value
        if name == "linalg.index":
            index_axes[res] = ir.IntegerAttr(bop.attributes["dim"]).value
        local[bop.results[0]] = res
        body.append((res, name, opnds, rest))
    out_arg = local[barg[-1]]
    out_read = any(out_arg in b[2] for b in body) or yield_name == out_arg
    st = Stmt(f"S{sid}", ndim, bounds, iters, ins, out, out_read, body, yield_name,
              [local[a] for a in barg[:n_ins]], out_arg, tuple(captures.values()), index_axes, float_predicates,
              nondefault_arith, fastmath_flags, integer_predicates, bitcast_types)
    if "aic.tag" in op.attributes:
        st.tag = ir.StringAttr(op.attributes["aic.tag"]).value
    if "aic.scalar" in op.attributes:          # exact scalar operand of a tagged statement (the body constant is rounded)
        st.scalar = ir.FloatAttr(op.attributes["aic.scalar"]).value
    return st


def _val(v, local, names):
    if v in local:
        return local[v]
    if v in names:
        return names[v]
    raise LinalgUnsupported("body references unknown value")
