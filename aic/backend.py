"""torch.compile backend: FX (ATen) -> MLIR -> LLVM, falling back to eager."""

import operator
import os
from copy import deepcopy
from itertools import chain as concatenate, groupby

import torch
from torch._dynamo.backends.common import aot_autograd
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import OperatorSupport
from torch.fx.passes.utils.fuser_utils import fuse_as_graphmodule

from .importer import UnsupportedOp, import_fx
from .importer.registry import lowering, module_bindings
from .importer.reinplace import reinplace
from .integration.sglang import bindings as _bindings  # noqa: F401  register runtime resolvers
from .policy import describe, hc_tail_enabled, is_eager

_DUMP_DIR = os.environ.get("AIC_DUMP_DIR")  # a path, or "1" for <repo>/.cache/aic_dump; unset = no dump
if _DUMP_DIR == "1":
    _DUMP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "aic_dump")
_SCHEDULE = os.environ.get("AIC_SCHEDULE", "base")  # base | poly
_TILE = int(os.environ.get("AIC_TILE", "32"))
_TARGET = os.environ.get("AIC_TARGET")  # Explicit override, otherwise follow the input device.
_BLOCK = tuple(int(x) for x in os.environ.get("AIC_BLOCK", "32,8").split(","))
_DUMP_FX = os.environ.get("AIC_DUMP_FX")  # a directory; unset = no FX dump
_FX_COUNT = 0
_EAGER = os.environ.get("AIC_EAGER") == "1"   # run every graph as eager (what a fallback does): measures the cost of the torch.compile path alone


def compile_fused(gm, inputs, kind, *, page=None, warps=None, policy_scalar=None):
    """Bind only the requested complete fusion. The caller owns the original forward."""
    from aic.targets.nvgpu.direct import compile_direct
    from .importer.driver import ImportTrace

    trace = ImportTrace()
    program, dump = import_fused(gm, inputs, kind, trace=trace)
    return compile_direct(program, inputs, dump, complete_kind=kind, page=page, warps=warps,
                          policy_scalar=policy_scalar, imported_group=trace.imported_group)


def complete_group(program, kind):
    """Require a single fusion covering every statement of an atomic call."""
    if len(program.groups) != 1:
        raise ValueError(f"incomplete {kind} region")
    group, = program.groups
    if group.kind != kind or not group.members or group.stmts != tuple(program.stmts):
        raise ValueError(f"unmatched {kind} region")
    return group


def import_fused(gm, inputs, kind, *, trace=None):
    """Import an atomic module call with explicit compute regions."""
    from aic.importer.driver import ImportTrace

    trace = trace or ImportTrace()
    text, _ = import_fx(gm, inputs, strided=True, compute_regions=True, trace=trace)
    # Only default, metadata-free module graphs have the canonical output ABI.
    if not any("val" in n.meta for n in gm.graph.nodes):
        trace.signature = trace.graph_signature(gm)
    return read_fused(text, kind, trace=trace, gm=gm)


def read_fused(text, kind, *, trace=None, gm=None, chip=None):
    """Select one complete module computation from its imported Linalg."""
    from pathlib import Path
    from aic.targets.nvgpu.linalg import read_linalg
    from aic.fusion.driver import FusionRequest

    dump = os.getenv("AIC_DUMP_DIR")
    if dump == "1":
        dump = Path(__file__).resolve().parents[1] / ".cache" / "aic_dump"
    if dump:
        dest = Path(dump)
        if gm is None:
            dump = dest = dest / kind
        dest.mkdir(parents=True, exist_ok=True)
        if gm is not None:
            (dest / f"{kind.removesuffix('_prepare')}.fx").write_text(gm.code)
        (dest / "0_input.mlir").write_text(text)
    program = read_linalg(text, fuse_special=True, dump_dir=dump, trace=trace,
                          chip=chip or os.getenv("AIC_CHIP", "sm_100a"), request=FusionRequest(kind))
    # The original call is atomic. Never run this synthetic decomposition
    # through FX partitioning, Poly or the eager reference on a miss.
    return program, dump


def _compile(gm: torch.fx.GraphModule, example_inputs):
    """Compile `gm` with aic; return a callable, or None when aic cannot take the graph (the reason is printed)."""
    if not example_inputs or not all(isinstance(x, torch.Tensor) for x in example_inputs):
        return None  # no tensor to take a device from (graph over Python scalars only), or symbolic inputs
    if any(_fusion_only(n) for n in gm.graph.nodes):
        return None
    want = _TARGET or example_inputs[0].device.type
    if want not in ("cuda", "cpu") or any(x.device.type != want for x in example_inputs):
        return None  # inputs not on the target device
    if want == "cpu" and any(x.dtype in (torch.bfloat16, torch.float8_e4m3fn) for x in example_inputs):
        return None  # NumPy cannot represent these input buffers.
    from .importer.driver import ImportTrace

    trace = ImportTrace()
    try:
        text, out_shapes = import_fx(
            gm, example_inputs, trace=trace, strided=(want == "cuda"), fast_math=os.environ.get("AIC_FAST_MATH") == "1",
            compute_regions=want == "cuda" and os.environ.get("AIC_COMPUTE_REGIONS") == "1",
        )
    except UnsupportedOp as e:
        print(f"[aic] fallback to eager: unsupported {e}")
        return None
    if _DUMP_DIR:
        os.makedirs(_DUMP_DIR, exist_ok=True)
    if want == "cuda":
        if _DUMP_DIR:
            open(os.path.join(_DUMP_DIR, "0_input.mlir"), "w").write(text)   # linalg-on-tensors before the GPU mapping
        from aic.targets.nvgpu.program import bind_poly
        from aic.targets.nvgpu.linalg import read_linalg
        from aic.core.errors import PolyUnsupported

        try:
            from .sched.nvgpu.target import resolve_chip

            chip = resolve_chip(device=example_inputs[0].device)
            program = read_linalg(text, fuse_special=True, dump_dir=_DUMP_DIR, trace=trace, chip=chip)
        except PolyUnsupported as e:
            print(f"[aic] GPU import unsupported ({e})")
            return None
        if os.getenv("AIC_COMPILE_MODE") != "poly":
            from aic.targets.nvgpu.direct import compile_direct

            try:
                direct = compile_direct(program, example_inputs, _DUMP_DIR, imported_group=trace.imported_group)
            except PolyUnsupported:
                direct = None
            if direct is not None:
                return direct
            if trace.chains and len(program.groups) > 1:
                local = _compile_regions(gm, example_inputs, trace.chains)
                if local is not None:
                    return local
        try:
            run = bind_poly(program, gm, text, out_shapes, _output_dtypes(gm), block=_BLOCK, dump_dir=_DUMP_DIR)
        except PolyUnsupported as e:
            print(f"[aic] whole GPU mapping declined ({e})")
            run = None
        if run is not None:
            return run
        # Poly may have rewritten its flat statements. Retry only independent
        # candidates from the original FX graph, never a decomposed operator.
        if trace.candidates:
            return _compile_regions(gm, example_inputs, (), candidates=_epilogue_tails(trace))
        return None
    from aic.targets.cpu.program import compile_cpu

    return compile_cpu(text, out_shapes, trace.output_dtypes, _output_dtypes(gm),
                       dump_dir=_DUMP_DIR, schedule=_SCHEDULE, tile=_TILE)


class _AicSupport(OperatorSupport):
    """A node aic has a lowering for. Anything else (custom ops such as sglang.halops_*, view, empty_like, ...) stays in eager."""

    def __init__(self, bound=()):
        super().__init__()
        self.bound = bound

    def is_node_supported(self, submodules, node):
        if node.op != "call_function" or node.is_impure() or node in self.bound:
            return False
        if node.target is operator.getitem:
            src = node.args[0]
            return isinstance(src, torch.fx.Node) and self.is_node_supported(submodules, src)
        return lowering(node.target) is not None and not is_eager(node)


class _Callable(torch.nn.Module):
    def __init__(self, fn, *, single=False):
        super().__init__()
        self.fn = fn
        self.single = single

    def forward(self, *args):
        result = self.fn(*args)
        if self.single and not isinstance(result, torch.Tensor):
            return result[0]
        return result


def _epilogue_tails(trace):
    """Recover the operator boundary and its closed P3 suffix from FX bindings."""
    from .fusion.registry import Priority

    for candidate in trace.candidates:
        if (candidate.priority == Priority.COMPUTE and candidate.root == candidate.positions[0]
                and candidate.kind in ("matmul", "addmm") and len(candidate.positions) >= 3):
            yield tuple(trace.nodes[i] for i in candidate.positions)


def _admit_tail(nodes, values):
    from aic.targets.nvgpu.matmul.direct import admit_original_epilogue

    inputs = tuple(dict.fromkeys(v for n in nodes for v in n.all_input_nodes if v not in nodes))
    args = [values.get(v, v.meta.get("val")) for v in inputs]
    return admit_original_epilogue(tuple(lowering(n.target).op_kind for n in nodes), args)


def _fusion_only(node):
    spec = lowering(node.target, regions=True) if node.op == "call_function" else None
    return spec is not None and spec.fusion_only


def _identity_to(node):
    if node.op != "call_method" or node.target != "to" or len(node.args) != 2 or node.kwargs:
        return False
    source, dtype = node.args
    value = source.meta.get("val", source.meta.get("example_value"))
    return isinstance(value, torch.Tensor) and value.dtype is dtype


def _special_windows(gm):
    """Use registered P0 lengths to bound import. Only the Fusion Driver decides legality."""
    from .fusion import special  # noqa: F401
    from .fusion.registry import Priority, registry

    # Dynamo may fetch weight.data between a producer and its consumer.
    # The read stays in FX and supplies an input to the replacement.
    get_data = getattr(torch._C._autograd, "_get_data_attr", None)
    nodes = [n for n in gm.graph.nodes if n.target is not get_data]
    for i, node in enumerate(nodes):
        if not _fusion_only(node):
            continue
        spec = lowering(node.target, regions=True)
        for rule in registry.lookup(Priority.SPECIAL, spec.op_kind, spec.family):
            if not rule.pattern:
                continue
            end = i
            for kind in rule.pattern:
                while end < len(nodes) and _identity_to(nodes[end]):
                    end += 1
                if end == len(nodes):
                    break
                n = nodes[end]
                if (n.op != "call_function" or n.is_impure() or is_eager(n)
                        or getattr(lowering(n.target, regions=True), "op_kind", None) != kind):
                    break
                end += 1
            else:
                yield rule.kind, tuple(nodes[i:end])


def compile_special_regions(gm, examples):
    """Probe single-result P0 windows without executing the surrounding graph."""
    if _EAGER or os.getenv("AIC_FUSE", "1") != "1" or os.getenv("AIC_COMPILE_MODE") == "poly":
        return gm
    chains = list(_special_windows(gm))
    if not chains or not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return gm
    return _compile_regions(gm, examples, chains, single_output=True) or gm


def _compile_regions(gm, examples, chains, *, candidates=(), single_output=False):
    """Replace only successfully bound FX subgraphs, keeping other original calls intact."""
    from aic.targets.nvgpu.direct import compile_direct
    from aic.core.errors import LinalgUnsupported
    from aic.targets.nvgpu.program import bind_poly
    from aic.targets.nvgpu.linalg import read_linalg
    from .importer.driver import ImportTrace

    nodes = tuple(gm.graph.nodes)
    values = dict(zip((n for n in nodes if n.op == "placeholder"), examples, strict=True))
    replacements = {}
    claimed = set()
    tails = ((None, c[1:]) for c in candidates if _admit_tail(c, values))
    for kind, chain in concatenate(chains, tails):
        if claimed.intersection(chain):
            continue
        tail = chain[-1]
        # Do not move a read across another operation or hide intermediate users.
        if any(set(n.users) != {successor} for n, successor in zip(chain, chain[1:])):
            continue
        if any(n not in chain and n.is_impure() for n in nodes[nodes.index(chain[0]):nodes.index(tail)]):
            continue
        users = []
        if kind is not None and not single_output:
            if not tail.users or not all(u.target is operator.getitem and type(u.args[1]) is int for u in tail.users):
                continue
            users = sorted(tail.users, key=lambda n: n.args[1])
            if [u.args[1] for u in users] != list(range(len(users))):
                continue
        inputs = tuple(dict.fromkeys(v for n in chain for v in n.all_input_nodes if v not in chain))
        args = [values.get(v, v.meta.get("val", v.meta.get("example_value"))) for v in inputs]
        if not all(isinstance(t, torch.Tensor) and t.is_cuda for t in args):
            continue
        if single_output and any(type(d) is not int for t in args for d in (*t.shape, *t.stride())):
            continue
        graph = torch.fx.Graph()
        env = {v: graph.placeholder(v.name) for v in inputs}
        for n in (*chain, *users):
            if single_output and _identity_to(n):
                env[n] = env[n.args[0]]
            else:
                env[n] = graph.node_copy(n, env.__getitem__)
        graph.output(tuple(env[u] for u in users) if users else (env[tail],))
        sub = torch.fx.GraphModule({}, graph)
        trace = ImportTrace()
        try:
            text, shapes = import_fx(sub, args, strided=True, compute_regions=True, trace=trace,
                                     fast_math=os.getenv("AIC_FAST_MATH") == "1")
            program = read_linalg(text, fuse_special=True, trace=trace)
            if kind is None:
                if len(program.groups) != 1 or program.groups[0].kind != "elementwise":
                    continue
                run = bind_poly(program, sub, text, shapes, _output_dtypes(sub), block=_BLOCK, dump_dir=_DUMP_DIR)
            else:
                run = compile_direct(program, args, complete_kind=kind, imported_group=trace.imported_group)
        except (UnsupportedOp, LinalgUnsupported):
            continue
        if run is not None:
            claimed.update(chain)
            replacements[tail] = (chain, inputs, (tail,), _Callable(run, single=single_output or kind is None))
    if not replacements:
        return None
    result = _rewrite(gm, replacements, {})
    return result if single_output else result.forward


def _partition_runs(gm, calls):
    """Do not move a read past an opaque call or a write through an alias."""
    partitioner = CapabilityBasedPartitioner(gm, _AicSupport(calls), allows_single_node_partition=True)
    owner = {n: part.id for part in partitioner.propose_partitions() for n in part.nodes}
    # Keep the original topological order, including boundaries between
    # interleaved partitions. A replacement is emitted at its last node.
    return [tuple(nodes) for key, nodes in groupby(gm.graph.nodes, owner.get) if key is not None]


def _compile_partitions(gm: torch.fx.GraphModule):
    """Bind against original nodes. Build a mixed graph only for successful bindings."""
    calls = module_bindings(gm)
    if not calls and not _has_foreign_node(gm):
        return None
    runs = _partition_runs(gm, calls)
    bound = {}
    for nodes in runs:
        sub, inputs, outputs = fuse_as_graphmodule(gm, nodes, "aic_partition")
        examples = [n.meta.get("val") for n in inputs]
        if not outputs or not all(isinstance(x, torch.Tensor) for x in examples):
            continue
        fn = _compile(sub, examples)
        if fn is not None:
            bound[nodes[-1]] = (nodes, inputs, outputs, _Callable(fn, single=len(outputs) == 1))

    if runs:
        print(f"[aic] partial compile: {len(bound)}/{len(runs)} aic regions compiled")
    return _rewrite(gm, bound, calls) if bound or calls else None


def _rewrite(gm, bound, calls):
    """Copy untouched FX nodes and install bound calls in their original order."""
    removed = {n for nodes, _, _, _ in bound.values() for n in nodes}
    graph = torch.fx.Graph()
    graph.set_codegen(deepcopy(gm.graph._codegen))
    root, env = {}, {}
    for node in gm.graph.nodes:
        if node in bound:
            _, inputs, outputs, module = bound[node]
            name = "aic_partition_" + node.name
            while hasattr(gm, name) or name in root:
                name += "_"
            root[name] = module
            result = graph.call_module(name, tuple(env[v] for v in inputs))
            for i, output in enumerate(outputs):
                env[output] = result if len(outputs) == 1 else graph.call_function(operator.getitem, (result, i))
                env[output].meta = dict(output.meta)
        elif node not in removed:
            if node.op in ("get_attr", "call_module"):
                root[node.target] = operator.attrgetter(node.target)(gm)
            env[node] = graph.node_copy(node, env.__getitem__)
            if node in calls:
                env[node].target = calls[node]
    return torch.fx.GraphModule(root, graph)


def _output_dtypes(gm):
    """torch dtype of each graph output, from the fake-tensor metadata (None when a result has none)."""
    out = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    out = out if isinstance(out, (tuple, list)) else (out,)
    dts = [o.meta["val"].dtype if isinstance(o, torch.fx.Node) and isinstance(o.meta.get("val"), torch.Tensor) else None for o in out]
    return dts if all(d is not None for d in dts) else None


def _fw_compiler(gm: torch.fx.GraphModule, example_inputs):
    if _EAGER:
        _dump_fx(gm, "full")
        return gm.forward

    if hc_tail_enabled() and any(_fusion_only(n) for n in gm.graph.nodes):
        return compile_special_regions(gm, example_inputs).forward
    candidate = reinplace(gm)
    _dump_fx(candidate, "full")
    if not any(is_eager(n) for n in candidate.graph.nodes):
        fn = _compile(candidate, example_inputs)
        if fn is not None:
            return fn
    mixed = _compile_partitions(gm)
    if mixed is not None:
        _dump_fx(mixed, "split")
        return mixed.forward
    return gm.forward


_MODULE_TAG = None   # (kind, path) of the module being compiled, set by module_tag()


class module_tag:
    """`with module_tag("moe", "model.layers.1.mlp"):` around the call that compiles a module: the graphs dumped meanwhile are named after the
    module and start with a comment saying which module it is. Torch compiles the module once per distinct graph, so a later module of the same
    class with the same shapes reuses the graph and the tag names the module that triggered the compile."""

    def __init__(self, kind, path):
        self.tag = (kind, path)

    def __enter__(self):
        global _MODULE_TAG
        self.prev, _MODULE_TAG = _MODULE_TAG, self.tag

    def __exit__(self, *exc):
        global _MODULE_TAG
        _MODULE_TAG = self.prev


def _dump_fx(gm, kind):
    """Dump the whole candidate (original for eager) and the selected mixed graph, if any."""
    global _FX_COUNT
    if not _DUMP_FX:
        return
    os.makedirs(_DUMP_FX, exist_ok=True)
    if kind == "full":
        _FX_COUNT += 1   # a new graph; its "split" dump shares the number
    name = f"{os.getpid()}_{_FX_COUNT - 1:04d}_{kind}"
    text = gm.print_readable(print_output=False)
    if _MODULE_TAG is not None:
        name += "_" + _MODULE_TAG[0]
        text = f"# aic module: kind={_MODULE_TAG[0]} path={_MODULE_TAG[1]}\n{text}"
    with open(os.path.join(_DUMP_FX, name + ".txt"), "w") as f:
        f.write(text)


def _has_foreign_node(gm):
    """True if the graph holds a call aic has no lowering for, so compiling the supported part alone can pay off."""
    return any(n.op == "call_function" and n.target is not operator.getitem and (lowering(n.target) is None or is_eager(n)) for n in gm.graph.nodes)


# keep_inference_input_mutations: an in-place write to an input stays in the graph (a copy_ that reinplace removes) instead of a copy-back
# of the whole buffer after the graph
_aot_backend = aot_autograd(fw_compiler=_fw_compiler, keep_inference_input_mutations=True)

print(f"[aic] ops kept eager: {describe()}")


def aic_backend(gm, example_inputs, **kwargs):
    """Preserve pure Indexer calls that AOT would otherwise decompose."""
    if not kwargs and os.environ.get("AIC_COMPUTE_REGIONS") == "1" and not any(
            getattr(x, "requires_grad", False) for x in example_inputs):
        from .fusion.special.indexer_k import K_TARGETS, Q_TARGETS

        nodes = [n for n in gm.graph.nodes if n.op not in ("placeholder", "output")]
        if all(n.op == "call_function" for n in nodes):
            targets = tuple(n.target for n in nodes)
            if targets in (K_TARGETS + (operator.getitem,) * 2, Q_TARGETS + (operator.getitem,) * 2):
                return _fw_compiler(gm, example_inputs)
    return _aot_backend(gm, example_inputs, **kwargs)
