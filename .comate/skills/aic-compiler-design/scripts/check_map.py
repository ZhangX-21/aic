"""Check source inventory, selected definitions and optional live AIC registrations."""
import argparse
import ast
import re
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
MAP = SKILL / "references" / "files.md"


def symbols(path):
    tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
    return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def check(root):
    source = root / "aic"
    if not (source / "core/codegen").is_dir():
        raise SystemExit("Run from the AIC repository or supply --root")
    found = {p.relative_to(root).as_posix(): p for p in source.rglob("*.py")}
    folders = {str(parent) for name in found for parent in Path(name).parents if parent != Path(".")}
    sections = {}
    documented = set()
    errors = []
    directory = ""
    anchors = 0
    for line in MAP.read_text(encoding="utf8").splitlines():
        if heading := re.fullmatch(r"## `(aic[^`]*)`", line):
            directory = heading[1]
            if directory in sections:
                errors.append(f"duplicate directory: {directory}")
            sections[directory] = set()
        if directory and (field := re.match(r"\*\*(Responsibility|Ownership boundary)\*\*\s+\S", line)):
            sections[directory].add(field[1])
        if row := re.match(r"\| `(\w+\.py)` \| (.+?) \| (.+?) \|$", line):
            name = f"{directory}/{row[1]}"
            if name in documented:
                errors.append(f"duplicate entry: {name}")
            documented.add(name)
            if name in found:
                defined = set(symbols(found[name]))
                for symbol in re.findall(r"`(\w+)`", row[3]):
                    anchors += 1
                    if symbol not in defined:
                        errors.append(f"missing definition: {name}::{symbol}")
    for folder in sorted(folders - sections.keys()):
        errors.append(f"undocumented directory: {folder}")
    for folder in sorted(sections.keys() - folders):
        errors.append(f"stale directory: {folder}")
    for folder, fields in sections.items():
        for missing in sorted({"Responsibility", "Ownership boundary"} - fields):
            errors.append(f"missing {missing}: {folder}")
    for name in sorted(found.keys() - documented):
        errors.append(f"undocumented: {name}")
    for name in sorted(documented - found.keys()):
        errors.append(f"stale entry: {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"OK: {len(folders)} directories, {len(found)} Python files, {anchors} top-level definitions")


def smoke(root):
    sys.path.insert(0, str(root))
    import torch
    import aic
    from aic.core.codegen.nvgpu.matmul import mma_sync, simt, tcgen05
    from aic.core.codegen.nvgpu.matmul.lowering import lower_schedule
    from aic.problems.matmul import MatmulProblem
    from aic.importer.quant import GROUP_QUANT_UE8M0
    from aic.importer.registry import ATEN
    from aic.sched.nvgpu.common.schedule import (
        MmaSyncSchedule, PersistentSchedule, SimtSchedule, SingleCtaSchedule,
    )

    if Path(aic.__file__).resolve().parent != (root / "aic").resolve():
        raise SystemExit("A different AIC checkout was imported")
    registrations = (torch.ops.aten.mm.default, torch.ops.aten.rms_norm.default,
                     torch.ops.aten._fused_rms_norm.default)
    for op in registrations:
        if op not in ATEN:
            raise SystemExit(f"missing registration: {op}")
    # The external caller owns the custom schema. Check production imports first.
    if "tests.ops.framework" in sys.modules:
        raise SystemExit("AIC imported the test framework")
    import tests.ops.framework  # noqa: F401

    group_quant = torch.ops.fixture_fx.group_quant_ue8m0.default
    if ATEN.get(group_quant) is not GROUP_QUANT_UE8M0:
        raise SystemExit(f"incorrect group quantization registration: {group_quant}")
    problem = MatmulProblem(1024, 1024, 1024)
    for schedule, expected in (
        (SimtSchedule((128, 64, 8, 8, 4), parts=4), simt),
        (MmaSyncSchedule((64, 64, 32, 2, 2), parts=4), mma_sync),
        (SingleCtaSchedule(128, 4, 1, parts=4), tcgen05),
        (PersistentSchedule(4, 4), tcgen05),
    ):
        backend, plan = lower_schedule(problem, schedule)
        depth = problem.k if expected is tcgen05 else problem.k // schedule.parts
        if backend is not expected or plan.schedule != schedule or plan.problem.k != depth:
            raise SystemExit(f"unexpected backend, schedule or K: {schedule}")
    print(f"OK: {len(registrations)} ATen registrations, 1 external FX registration, "
          "4 schedules, 3 backends (no kernel launch)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--smoke", action="store_true", help="also import AIC with its PyTorch and MLIR dependencies")
    args = parser.parse_args()
    check(args.root)
    if args.smoke:
        smoke(args.root)
