"""Check dependencies even when an emitter is imported inside a function."""

import ast
import subprocess
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
CUDA = ROOT / "aic/core/codegen/nvgpu"


def dependencies(path, package):
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = resolve_name("." * node.level + (node.module or ""), package)
            yield target
            yield from (target + "." + a.name for a in node.names)


def test_shared_imports_stay_lightweight():
    subprocess.run([sys.executable, "-c", """
import sys
import aic
from aic.core.errors import LinalgUnsupported, PolyUnsupported
from aic.core.codegen.nvgpu.spec import KernelSpec
from aic.sched import state

assert LinalgUnsupported is PolyUnsupported is state.PolyUnsupported
assert not {"aic.backend", "aic.targets", "torch", "islpy", "mlir.ir"}.intersection(sys.modules)

from aic.targets.nvgpu import direct
assert not {"aic.targets.nvgpu.sm100.hc_tail", "aic.targets.nvgpu.sm100.mla.indexer"}.intersection(sys.modules)
"""], cwd=ROOT, check=True)


def test_physical_plan_dependencies():
    modules = {}
    for folder in ("attention", "matmul/tcgen05", "sm100"):
        for path in (CUDA / folder).rglob("*.py"):
            name = ".".join(path.relative_to(ROOT).with_suffix("").parts)
            modules[name.removesuffix(".__init__")] = path
    graph = {}
    prefix = "aic.core.codegen.nvgpu.sm100."
    private = {"hca", "mla", "mhc", "mlp"}
    for name, path in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        imports = set(dependencies(path, package)) & modules.keys()
        graph[name] = imports
        for target in imports:
            family = target.removeprefix(prefix).split(".")[0]
            if family in private:
                assert name.startswith(prefix + family + "."), (name, target)
            if target.endswith(".tcgen05.fp8_lowering"):
                assert name.endswith(".tcgen05.fp8"), (name, target)
    TopologicalSorter(graph).prepare()


def test_qnorm_projection_uses_hca_emitters(monkeypatch):
    from aic.targets.nvgpu.sm100.hca import input as hca_input
    from aic.problems.hca.qkv_prep import QkvPrepProblem

    class Emitted(Exception):
        pass

    def inspect(source, chip, ptx):
        assert "qnorm_up" in source
        raise Emitted

    from aic.targets.nvgpu import runtime

    monkeypatch.setattr(runtime, "compile_to_ptx", inspect)
    group = SimpleNamespace(kind="hca_qnorm", outputs=range(7))
    with pytest.raises(Emitted):
        hca_input.prepare(group, (QkvPrepProblem(3, 1024, 1600), (1e-6, 1e-6)), None)


def test_nvgpu_execution_boundaries():
    target = ROOT / "aic/targets/nvgpu"
    for file in ("program", "direct", "runtime", "cuda"):
        imports = set(dependencies(target / f"{file}.py", "aic.targets.nvgpu"))
        if file == "cuda":
            assert not any(name.startswith("aic.") for name in imports)
        if file in ("direct", "program"):
            assert not any(name.startswith("aic.core.codegen.") for name in imports)
        if file in ("program", "runtime"):
            assert not any(name.startswith(("aic.targets.nvgpu.sm100", "aic.targets.nvgpu.matmul")) for name in imports)
    for path in target.rglob("*.py"):
        if path.name != "cuda.py":
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Attribute):
                    assert not node.attr.startswith(("cuModule", "cuFunc", "cuLaunch", "cuOccupancy", "cuTensorMap")), path
