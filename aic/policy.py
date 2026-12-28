"""Which ATen ops aic may compile and which stay eager for now.

Every node the importer has no lowering for (custom ops, higher-order ops, stream events, ...) is eager anyway. This list is for ops aic does
have a lowering for but that should not be compiled yet: an eager op splits the graph there, the neighbouring runs of compilable ops are
still compiled.

    AIC_EAGER_OPS=aten.mul,aten.sigmoid.default   also keep these eager ("all": keep every op eager)
    AIC_COMPILE_OPS=aten.mm                       compile these although a list says eager ("all": compile everything, ignore the lists)

    AIC_COMPILE_FROM=layernorm.py,activation.py   compile ONLY the nodes that come from these source files (substring of the node's stack
                                                  trace); every other node stays eager. For trying aic on a few model ops first.

A name is either an overload (`aten.mul.Tensor`) or a whole op (`aten.mul`, every overload).

Modules. The model registers its big modules as custom ops (sglang halops_custom_ops.register_module: path, kind, parent). A module op is
opaque by default: the model runs it as it is. aic processes the modules named here: the module is compiled as a graph of its own, and the
modules inside it show up in that graph as nested module ops, each of which this policy decides again.

    AIC_PROCESS_MODULES=moe,model.layers.0.self_attn   process every module of kind `moe`, and the module at that path

A name is a module kind (`chain`, `layer`, `attention`, `moe`, `mlp`, `hc`) or a substring of the module's path. A module inside a processed
module is not a separate decision unless it is a nested module op: naming the big module is enough.
"""

import os
from functools import lru_cache

import torch

# op -> why it is not compiled yet. Empty: today every op with a lowering is compiled (tests/benches and the MLA decode attention, which is
# matched as a whole graph around bmm / softmax, rely on that). Candidate entries, from the decode analysis in ANALYSIS.md:
#   "aten.mm" / "aten.bmm" / "aten.addmm": float32 only; the tuned tensor-core path is A100 TF32, the B200 library GEMMs are faster.
# Use AIC_EAGER_OPS=aten.mm,aten.bmm,aten.addmm to try it without editing the file.
DEFAULT_EAGER = {}


def _split(value):
    return tuple(x.strip() for x in value.split(",") if x.strip())


@lru_cache(maxsize=None)
def _resolve(eager_env, compile_env):
    from .importer.registry import ATEN

    every = {str(t) for t, spec in ATEN.items() if spec.fn is not None}
    eager = set(every) if "all" in _split(eager_env) else set(_split(eager_env))
    return frozenset(eager | set(DEFAULT_EAGER)), frozenset(_split(compile_env))


def _names(target):
    full = str(target)
    if isinstance(target, torch._ops.OpOverloadPacket) and target.overloads() == ["default"]:
        return full + ".default", full
    return full, full.rsplit(".", 1)[0]


def disabled_rewrites():
    """Keep the existing environment switch for FX preparation and registered bindings."""
    return _split(os.getenv("AIC_DISABLE_PASSES", ""))


def hc_tail_enabled():
    return os.getenv("AIC_HC_TAIL") == "1" and "hc_tail" not in disabled_rewrites()


def _from_files():
    return _split(os.environ.get("AIC_COMPILE_FROM", ""))


def is_eager(node) -> bool:
    """True if `node` is an op that has an aic lowering but is kept eager: it is on the eager list, or AIC_COMPILE_FROM is set and the node
    does not come from one of those source files."""
    t = node.target
    if node.op != "call_function" or not isinstance(t, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        return False
    only = _from_files()
    if only and not any(f in (node.meta.get("stack_trace") or "") for f in only):
        return True
    eager, compile_ = _resolve(os.environ.get("AIC_EAGER_OPS", ""), os.environ.get("AIC_COMPILE_OPS", ""))
    full, packet = _names(t)
    if "all" in compile_ or full in compile_ or packet in compile_:
        return False
    return full in eager or packet in eager


def describe() -> str:
    eager, compile_ = _resolve(os.environ.get("AIC_EAGER_OPS", ""), os.environ.get("AIC_COMPILE_OPS", ""))
    names = "none (AIC_COMPILE_OPS=all)" if "all" in compile_ else (", ".join(sorted(eager - compile_)) if eager - compile_ else "none")
    only = _from_files()
    return names + (f"; compile only nodes from: {', '.join(only)}" if only else "")


def module_mode(kind, path) -> str:
    """`process` if AIC_PROCESS_MODULES names this module (its kind, or a substring of its path), else `opaque`."""
    names = _split(os.environ.get("AIC_PROCESS_MODULES", ""))
    if any(n == kind or (n != "" and n in (path or "")) for n in names):
        return "process"
    return "opaque"


def describe_modules() -> str:
    names = _split(os.environ.get("AIC_PROCESS_MODULES", ""))
    return ", ".join(names) if names else "none (every module op is opaque)"
