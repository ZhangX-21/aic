"""Problem descriptions must be usable without a backend, target or live tensor."""
import ast
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import sys
from types import UnionType
from typing import get_args, get_origin, get_type_hints

import pytest

from aic.targets.nvgpu.common.collective import peer_ranges
from aic.targets.nvgpu.common.tail import valid_tail_inputs
from aic.core.errors import PolyUnsupported
from aic.problems.communication.agpush import PushProblem
from aic.problems.group_quant import scale_strides
from aic.problems.hca.core import CoreProblem, FLASH_LAYOUT
from aic.problems.hca.projection import GateProblem, WoBProblem
from aic.problems.mla.projection import MLA_SHAPES, MlaProjectionProblem, TailGateProblem, TailOutputProblem
from aic.problems.mlp.projection import DownAllReduceProblem
from aic.problems.mlp.situ_quant import SituQuantProblem
from aic.sched.nvgpu.sm100.mlp.situ_quant import situ_quant_schedule
from aic.sched.nvgpu.sm100.projection.select import projection_schedule

ROOT = Path(__file__).resolve().parents[2] / "aic"
PROBLEMS = ROOT / "problems"


def imports(path):
    package = ".".join(path.parent.relative_to(ROOT.parent).parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            yield from (source + "." + alias.name for alias in node.names)


def check_problem_access(source):
    # Check aliases and local imports, including reads inside uncalled methods.
    forbidden = {"getenv", "getenvb", "environ", "environb", "putenv", "unsetenv",
                 "__import__", "import_module", "eval", "exec"}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name not in forbidden and alias.name != "*", alias.name
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, node.attr
            # Detect compiler objects accessed by structure without an import.
            assert node.attr not in {"stmts", "iters", "ins", "out_read", "array", "scalar_ssa"}, node.attr
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden, node.id
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                assert node.args[1].value not in forbidden


@pytest.mark.parametrize("source", [
    "def extract(st): return st.ins[0].array",
    "def parse(program): return program.stmts",
    "def read(operand): return operand.scalar_ssa",
    "import os as env; env.getenv('ROWS')",
    "from os import environ as config",
    "from importlib import import_module as load",
    "def f(): return __import__('torch')",
    "import os; getattr(os, 'environ')",
])
def test_forbidden_access(source):
    with pytest.raises(AssertionError):
        check_problem_access(source)


def test_problem_dependencies():
    groups = {p.name for p in PROBLEMS.iterdir() if p.is_dir() and not p.name.startswith("_")}
    for path in PROBLEMS.rglob("*.py"):
        check_problem_access(path.read_text())
        for name in imports(path):
            if name.partition(".")[0] in sys.stdlib_module_names:
                continue
            if name == "aic.core.dtypes" or name.startswith("aic.core.dtypes."):
                continue
            assert name.startswith("aic.problems."), (path, name)
            owner = name.split(".")[2]
            if owner in groups:
                assert path.is_relative_to(PROBLEMS / owner), (path, name)


def immutable_type(annotation):
    if get_origin(annotation) in (tuple, UnionType):
        return all(t is Ellipsis or immutable_type(t) for t in get_args(annotation))
    return (annotation in (int, float, str, bool, type(None))
            or isinstance(annotation, type) and issubclass(annotation, Enum))


def test_problem_value_types():
    for path in PROBLEMS.rglob("*.py"):
        module = import_module(".".join(path.relative_to(ROOT.parent).with_suffix("").parts))
        for cls in vars(module).values():
            if isinstance(cls, type) and cls.__module__ == module.__name__ and not issubclass(cls, Enum):
                assert is_dataclass(cls) and cls.__dataclass_params__.frozen, cls
                assert cls.__hash__ is not None, cls
                hints = get_type_hints(cls)
                for field in fields(cls):
                    assert immutable_type(hints[field.name]), (cls, field.name)


def test_retired_problem_package():
    assert not list((ROOT / "core" / "problems").rglob("*.py"))
    for path in ROOT.rglob("*.py"):
        if "problems" in path.read_text():
            assert not any(name.split(".")[:3] == ["aic", "core", "problems"] for name in imports(path)), path


def test_projection_roles_are_explicit():
    gate = MlaProjectionProblem(1, "gate", *MLA_SHAPES["gate"])
    query = MlaProjectionProblem(1, "q_b", *MLA_SHAPES["q_b"])
    assert (gate.outputs, gate.features) == (query.outputs, query.features)
    assert len({gate, query}) == 2
    with pytest.raises(PolyUnsupported):
        projection_schedule(MlaProjectionProblem(1, "other", gate.outputs, gate.features))
    assert not isinstance(TailGateProblem(6), GateProblem)
    assert not isinstance(TailOutputProblem(6), WoBProblem)
    assert projection_schedule(TailGateProblem(6)).tile_rows == 32
    assert projection_schedule(GateProblem(6)).tile_rows == 16
    assert projection_schedule(TailOutputProblem(6)).stages == 3
    assert projection_schedule(WoBProblem(6)).stages == 4


def test_logical_groups_and_target_admission():
    for p in (SituQuantProblem(9), SituQuantProblem(1, hidden=32)):
        p.validate()
        with pytest.raises(PolyUnsupported):
            situ_quant_schedule(p)
    for p in (SituQuantProblem(True), SituQuantProblem(0), SituQuantProblem(1, hidden=31)):
        with pytest.raises(ValueError):
            p.validate()
        with pytest.raises(PolyUnsupported):
            situ_quant_schedule(p)


def test_external_layouts():
    assert scale_strides(5) == (1, 8)
    assert CoreProblem(3, 74752, 18, 37376).tiles == 18
    assert CoreProblem(3, 74752, 18, 37376, FLASH_LAYOUT).tiles == 19


def test_binding_constraints_stay_outside_logical_payload():
    assert [f.name for f in fields(PushProblem)] == ["world", "elements", "dtype"]
    assert not any(hasattr(DownAllReduceProblem, key) for key in ("slot_bytes", "units", "max_rows"))
    assert not valid_tail_inputs(1, 4096, ())
    assert not valid_tail_inputs(1, 4096, (None,) * 8)
    assert peer_ranges(1, 8192, 0, 1, [16, 32784]) == [(16, 32784), (32784, 65552)]
    for peers in ([16, 32], [17, 32784], [16, 2**63 - 16]):
        assert peer_ranges(1, 8192, 0, 1, peers) is None


def test_isolated_problem_imports():
    # Ignore site packages, the working directory, PYTHONPATH and pytest's imports.
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", """
import importlib
import pathlib
import sys
root = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(root))
for path in (root / "aic/problems").rglob("*.py"):
    name = ".".join(path.relative_to(root).with_suffix("").parts).removesuffix(".__init__")
    importlib.import_module(name)
from aic.problems.matmul import MatmulProblem
assert MatmulProblem(2, 3, 4).buffer_shapes == ((2, 4), (4, 3), (2, 3))
for name in sys.modules:
    if name.startswith("aic."):
        assert name in {"aic.core", "aic.core.dtypes", "aic.problems"} or name.startswith("aic.problems."), name
    assert name.partition(".")[0] not in {"torch", "mlir", "triton"}, name
""", str(ROOT.parent)], check=True)


def test_public_backend_loads_resolvers_once():
    subprocess.run([sys.executable, "-c", """
import aic
from aic import aic_backend, compile_special_regions
from aic.importer.registry import ATEN
assert aic_backend is aic.backend.aic_backend is aic.aic_backend
assert compile_special_regions is aic.backend.compile_special_regions
assert ATEN["sglang.module_mlp.default"].bind is not None
assert ATEN["sglang.module_attention.default"].bind is not None
"""], cwd=ROOT.parent, check=True)


def test_problem_hash_and_equality():
    from aic.core.dtypes import bfloat16, float32
    from aic.problems.matmul import MatmulProblem
    from aic.problems.reduction import ReductionOp, ReductionProblem

    p = MatmulProblem(1, 128, 256)
    reduction = ReductionProblem((2, 8), 1, ReductionOp.SUM, (bfloat16,), float32)
    for item in (p, reduction, GateProblem(2), TailGateProblem(2), PushProblem(4, 128, bfloat16)):
        assert {item: 1}[replace(item)] == 1
    assert len({p, replace(p, dtype_out=bfloat16), replace(p, dtype_acc=bfloat16)}) == 3


def test_gated_semantics_and_target_limits():
    from aic.problems.projection import validate_gated_inputs

    for cls in (GateProblem, WoBProblem, TailGateProblem, TailOutputProblem):
        p = cls(9)
        validate_gated_inputs(p)
        with pytest.raises(PolyUnsupported):
            projection_schedule(p)
        for invalid in (replace(p, rows=1, quant_in=not p.quant_in), replace(p, rows=1, features=1)):
            with pytest.raises(ValueError):
                validate_gated_inputs(invalid)
            with pytest.raises(PolyUnsupported):
                projection_schedule(invalid)


def test_multicast_offsets_match_physical_plan():
    from aic.core.codegen.nvgpu.sm100.communication.lowering import MulticastLayout, lower_oneshot
    from aic.core.codegen.nvgpu.sm100.projection.lowering import DOWN_LAYOUT, DOWN_SLOT_BYTES
    from aic.problems.communication.oneshot_ar import OneShotProblem

    p = OneShotProblem(1, 4096, 4)
    for layout, size in [(DOWN_LAYOUT, DOWN_SLOT_BYTES), (MulticastLayout(4, 16, p.width),
                                                         lower_oneshot(p, 16).slot_bytes)]:
        rows, width = layout.buffer_shape
        assert rows * width * 2 == 2 * layout.world * size
        assert [layout.rank_offset(i) for i in range(4)] == [0, size, 2 * size, 3 * size]


def test_composite_inputs_are_immutable():
    from aic.core.dtypes import bfloat16, float32
    from aic.problems.elementwise import ElementwiseProblem
    from aic.problems.reduction import ReductionOp, ReductionProblem

    elementwise = ElementwiseProblem((2, 8), (0, 1), (bfloat16,), float32)
    reduction = ReductionProblem((2, 8), 1, ReductionOp.SUM, (bfloat16,), float32)
    for problem, names in ((elementwise, ("bounds", "parallel", "input_types")),
                           (reduction, ("shape", "input_types"))):
        assert {problem: 1}[replace(problem)] == 1
        for name in names:
            values = list(getattr(problem, name))
            for invalid in (values, (values,)):
                with pytest.raises(TypeError):
                    replace(problem, **{name: invalid})


def test_down_world_is_logical_and_checked_before_binding():
    from aic.core.codegen.nvgpu.sm100.projection.lowering import lower_projection

    p = DownAllReduceProblem(1)
    assert p == replace(p, world=4)
    plan = lower_projection(p)
    for world in (2, 8):
        other = replace(p, world=world)
        assert len({p, other}) == 2
        with pytest.raises(PolyUnsupported, match="four ranks"):
            projection_schedule(other)
        with pytest.raises(PolyUnsupported, match="multicast layout"):
            replace(plan, problem=other)
    for world in (True, 0, -1, 4.0):
        with pytest.raises(ValueError):
            replace(p, world=world)


def test_gated_geometry_requires_explicit_role():
    from aic.problems.projection import GateProjection, OutputProjection, validate_gated_inputs

    for p in (GateProjection(1, False, 2048, 1024), OutputProjection(1, True, 4096, 2048)):
        with pytest.raises(ValueError, match="dimensions"):
            validate_gated_inputs(p)
    for cls in (GateProblem, WoBProblem, TailGateProblem, TailOutputProblem):
        p = cls(1)
        with pytest.raises(ValueError, match="dimensions"):
            validate_gated_inputs(replace(p, outputs=p.outputs * 2))
