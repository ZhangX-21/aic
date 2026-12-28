"""FX graph walk: placeholders -> to_tensor, aten calls -> the category lowerings, outputs -> destination-passing memrefs."""

import operator
from types import FunctionType

import torch

from aic.core.codegen.layout import canonical_strides
from aic.core.dialects import bufferization, compute
from aic.fusion.attention import match_attention

from .attention import attention_options, decode_signature
from .common import HALF_DTYPES, ImporterEmitter, UnsupportedOp, fx_arg, memref_type, tensor_tuple, tensor_type
from .registry import lowering
from .view import slice_view


class ImportTrace:
    """One import only. Never persist FX nodes or reuse them for edited IR."""

    def __init__(self):
        self.nodes = []
        self.output_dtypes = []
        self.text = None
        self._source = None
        self.chains = []
        self.signature = None
        self.imported_group = None
        self.candidates = ()  # indices into nodes, never MLIR handles

    @staticmethod
    def graph_signature(gm):
        """Capture argument roles, constants and ordered returns, independent of node names."""
        order = {n: ("node", i) for i, n in enumerate(gm.graph.nodes)}
        return tuple((n.op, None if n.op == "placeholder" else n.target,
                      torch.fx.node.map_arg((n.args, n.kwargs), order.__getitem__)) for n in order)

    def _finish(self, gm, text, *, closed_signature=None):
        self.text = text
        self._source = text, tuple(self.nodes), self.graph_signature(gm), gm, closed_signature

    def current(self, text):
        if self._source is None or self.text != text:
            return False
        source, nodes, signature, gm, _ = self._source
        return (source == text and tuple(self.nodes) == nodes and self.signature in (None, signature)
                and self.graph_signature(gm) == signature)

    def closed_call(self):
        """Retain only immutable parameters, never FX nodes, on a Program."""
        _, _, _, gm, closed_signature = self._source
        if closed_signature:
            return closed_signature
        nodes = tuple(gm.graph.nodes)
        calls = [n for n in nodes if n.op == "call_function" and n.target is not operator.getitem]
        if len(calls) == 2 and calls[-1].target is torch.ops.aten._scaled_mm.default:
            from aic.fusion.special.fp8 import scaled_mm_call

            return scaled_mm_call(nodes, *calls)
        if len(calls) != 1:
            return None
        call, = calls
        inputs = tuple(n for n in nodes if n.op == "placeholder")
        if (call.kwargs or tuple(n for n in call.args if isinstance(n, torch.fx.Node)) != inputs
                or any(not isinstance(n, torch.fx.Node) and type(n) not in (int, float, bool) for n in call.args)):
            return None
        from .replay import call_kind

        kind = call_kind(call.target)
        if kind is None:
            return None
        results = len(self.output_dtypes)
        if results == 1:
            if nodes != (*inputs, call, nodes[-1]) or nodes[-1].args[0] not in (call, (call,), [call]):
                return None
        elif not self.whole_abi((call,), results):
            return None
        params = tuple(None if isinstance(n, torch.fx.Node) else n for n in call.args)
        return kind, params, results

    def single_result_abi(self):
        """A direct linear chain consumes its predecessor first and returns just its last tensor."""
        nodes = self.nodes
        graph = tuple(nodes[0].graph.nodes)
        inputs = tuple(dict.fromkeys(v for n in nodes for v in n.all_input_nodes if v not in nodes))
        output = graph[-1].args[0]
        return (graph[:-1] == (*inputs, *nodes) and all(v.op == "placeholder" for v in inputs)
                and all(b.args and b.args[0] is a for a, b in zip(nodes, nodes[1:]))
                and output in (nodes[-1], (nodes[-1],), [nodes[-1]]))

    def matches_chain(self, nodes, targets, results):
        """Check exact overloads and the data operand of each imported call."""
        if tuple(n.target for n in nodes) != targets:
            return False
        if any(not n.args or n.args[0] is not prev for prev, n in zip(nodes, nodes[1:])):
            return False
        return len(nodes) != len(self.nodes) or self.whole_abi(nodes, results)

    def whole_abi(self, nodes, results):
        """Check first-use input order and the complete ordered output tuple."""
        graph = tuple(nodes[0].graph.nodes)
        inputs = tuple(dict.fromkeys(v for n in nodes for v in n.all_input_nodes if v not in nodes))
        if inputs != tuple(n for n in graph if n.op == "placeholder"):
            return False
        outputs = graph[-1].args[0]
        return (isinstance(outputs, (tuple, list)) and len(outputs) == results
                and len(graph) == len(inputs) + len(nodes) + results + 1
                and all(isinstance(v, torch.fx.Node) and v.target is operator.getitem
                        and v.args == (nodes[-1], i) for i, v in enumerate(outputs)))


def _emit_compute(em, spec, node, args, options):
    """Run the ordinary lowering once, wrapping only its tensor-producing operations."""
    start = len(em.lines)
    result = spec.fn(em, node, args, **options)
    multiple = result[1] is None
    tensors = result[0][1] if multiple else [result]
    lines = em.lines[start:]
    del em.lines[start:]
    outputs = [(name, tensor_type(shape, em.dtype_of(name))) for name, shape in tensors]
    attrs = spec.semantics(node) if spec.semantics else {}
    if spec.family:
        attrs = dict(attrs, family=spec.family)
    target = node.target
    origin = f"{target.__module__}.{target.__qualname__}" if isinstance(target, FunctionType) else str(target)
    names = compute.compute(em, spec.op_kind, origin, lines, outputs, attrs)
    exposed = []
    for name, (inner, shape) in zip(names, tensors, strict=True):
        em.dt[name] = em.dtype_of(inner)
        if inner in em.output_strides:
            em.output_strides[name] = em.output_strides[inner]
        exposed.append((name, shape))
    return tensor_tuple(*exposed) if multiple else exposed[0]


def _import_fx(gm: torch.fx.GraphModule, example_inputs, func_name, em, strided=False, out_layouts=None,
               compute_regions=False, trace=None):
    """Return (mlir_text, output_shapes).

    The generated function uses destination passing: all inputs and outputs are memref arguments, so the Python side owns every
    buffer. Argument and result memrefs have the element type of the torch tensor; with strided=True the inputs keep their strides
    (a view such as big[:, a:b] is read in place), and the results get the dtype and strides of `out_layouts` (a list of
    (dtype, strides) per output, e.g. a caller-provided out= buffer) or else of the node's fake-tensor metadata (empty_like
    semantics). With strided=False everything is dense row-major, as the torch.compile backend feeds it."""
    if trace is not None and trace.text is not None:
        raise ValueError("use a fresh ImportTrace for each graph")
    devices = {x.device for x in example_inputs}
    if len(devices) > 1:
        raise UnsupportedOp("mixed input devices")
    kinds = {x.dtype for x in example_inputs}
    roles = match_attention(gm) if len(kinds) == 1 and kinds.intersection(HALF_DTYPES) else None
    em.device = next(iter(devices), None)
    em.gpu = bool(strided)          # the cuda target (the only one that takes reshape views, see view._reshape)
    in_args, outs = [], []
    idx = 0
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if idx >= len(example_inputs):
                raise UnsupportedOp("missing example input")
            ex = example_inputs[idx]
            shape = list(ex.shape)
            name = f"%in{idx}"
            st = canonical_strides(shape, ex.stride()) if strided else None
            in_args.append((name, memref_type(shape, ex.dtype, st)))
            t = em.input_tensor(in_args[-1], shape, ex.dtype)
            if st is not None:
                em.strided_inputs.add(t)
            em.vals[node] = (t, shape)
            idx += 1
        elif node.op == "call_function":
            if node.target is operator.getitem:
                if len(node.args) != 2 or type(node.args[1]) is not int:
                    raise UnsupportedOp("expected a static integer result index")
                src = em.vals.get(node.args[0])
                if isinstance(src, tuple) and src and isinstance(src[0], tuple) and src[0][0] == "tuple":
                    if not -len(src[0][1]) <= node.args[1] < len(src[0][1]):
                        raise UnsupportedOp("tuple result index out of range")
                    em.vals[node] = src[0][1][node.args[1]]          # one result of an op that returns several tensors
                    continue
                if not (isinstance(src, tuple) and src and isinstance(src[0], tuple) and src[0][0] == "split"):
                    raise UnsupportedOp("getitem")
                _, a, sa, dim, starts, sizes = src[0]
                k = node.args[1]
                if not -len(sizes) <= k < len(sizes):
                    raise UnsupportedOp("split result index out of range")
                em.vals[node] = slice_view(em, a, sa, dim, starts[k], starts[k] + sizes[k])
                continue
            spec = lowering(node.target, regions=compute_regions)
            if spec is None:
                raise UnsupportedOp(str(node.target))
            # Resolve missing leading operands by schema position, never kwargs insertion order.
            operands = node.args
            if len(operands) < spec.tensors:
                if not isinstance(node.target, torch._ops.OpOverload):
                    raise UnsupportedOp(f"missing positional operands in {node.target}")
                schema = node.target._schema.arguments
                operands = tuple(fx_arg(node, i, arg.name) for i, arg in enumerate(schema[:spec.tensors]))
            required = spec.tensors
            if spec.scalar_rhs and len(operands) >= 2 and type(operands[1]) in (int, float):
                required = 1
            if len(operands) < required or any(not isinstance(a, torch.fx.Node) for a in operands[:required]):
                raise UnsupportedOp(f"non-tensor operand in {node.target}")
            if node.kwargs.get("alpha", 1) != 1 or (spec.scalar_rhs and len(node.args) > 2):
                raise UnsupportedOp("unsupported alpha or extra operand")
            args = [em.vals[a] for a in operands if isinstance(a, torch.fx.Node)]
            role = roles.get(node) if roles else None
            if role is None and not spec.typed:
                bad = [em.dtype_of(a) for a, _ in args if em.dtype_of(a) is not torch.float32]
                if bad:
                    raise UnsupportedOp(f"{node.target} on {bad[0]} (only float32 is implemented for this op)")
            options = attention_options(node, role) if role is not None else {}
            if (compute_regions and spec.op_kind
                    and (spec.region_if is None or spec.region_if(node))):
                em.vals[node] = _emit_compute(em, spec, node, args, options)
                if trace is not None:
                    trace.nodes.append(node)
            else:
                em.vals[node] = spec.fn(em, node, args, **options)
        elif node.op == "output":
            rets = node.args[0]
            rets = rets if isinstance(rets, (tuple, list)) else (rets,)
            for r in rets:
                if not isinstance(r, torch.fx.Node) or r not in em.vals:
                    raise UnsupportedOp("expected a tensor output")
                value, shape = em.vals[r]
                if shape is None:
                    if value[0] != "tuple":
                        raise UnsupportedOp("split list output requires explicit getitem")
                    outs.extend((item, r) for item in value[1])
                else:
                    outs.append(((value, shape), r))
        else:
            raise UnsupportedOp(node.op)

    if idx != len(example_inputs):
        raise UnsupportedOp("unexpected example input")
    out_args, out_shapes = [], []
    for i, ((v, shape), rnode) in enumerate(outs):
        dt = em.dtype_of(v)
        if trace is not None:
            trace.output_dtypes.append(dt)
        if out_layouts is not None:
            odt, ostr = out_layouts[i]
            if odt is not dt:
                raise UnsupportedOp(f"output {i} is {dt} but the out buffer is {odt}")
        else:
            meta = rnode.meta.get("val")
            ostr = meta.stride() if strided and isinstance(meta, torch.Tensor) else None
        if strided and out_layouts is None and v in em.output_strides:
            ostr = em.output_strides[v]
        elif ostr is not None:
            ostr = canonical_strides(shape, ostr)
        out_args.append((f"%out{i}", memref_type(shape, dt, ostr)))
        tyv = tensor_type(shape, dt)
        bufferization.materialize_in_destination(em, (v, tyv), out_args[-1])
        out_shapes.append(shape)
    text = em.module(func_name, in_args + out_args)
    if trace is not None:
        trace._finish(gm, text, closed_signature=decode_signature(roles) if roles else None)
    return text, out_shapes


def import_fx(gm: torch.fx.GraphModule, example_inputs, func_name="main", strided=False, out_layouts=None, fast_math=False,
              *, compute_regions=False, trace=None):
    """Import typed operators. Closed chains keep their original FX boundaries."""
    em = ImporterEmitter(fast_math=fast_math)
    return _import_fx(gm, example_inputs, func_name, em, strided, out_layouts, compute_regions, trace)
