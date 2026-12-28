"""Inspect dialect interfaces or run live checks without a checked-in snapshot.

With no arguments print the inventory as TSV. Use --check for structure and
builder probes, or --trace, --probe and --report for an on-demand comparison.
"""

import argparse
import ast
import importlib
import inspect
import json
from pathlib import Path
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DIALECTS = ROOT / "aic/core/dialects"


def trace(path):
    import pytest
    from aic.core.ir.builder import Value

    monitor = sys.monitoring
    tool = next(i for i in range(6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "aic-dialects")
    counts = defaultdict(lambda: defaultdict(int))
    modules = {str(p.resolve()): p.stem for p in DIALECTS.glob("*.py")}

    def returned(code, offset, result):
        module = modules.get(code.co_filename)
        name = code.co_qualname
        if module == "nvvm" and name == "_sreg_builder.<locals>.read":
            mnemonic = sys._getframe(1).f_locals["mnemonic"]
            name = mnemonic.removeprefix("nvvm.").replace(".", "_")
        if not module or "<" in name or code.co_name.startswith("_"):
            return monitor.DISABLE
        values = result if isinstance(result, (tuple, list)) else (result,)
        kinds = set()
        for v in values:
            if isinstance(v, Value):
                kinds.add("typed")
            elif isinstance(v, str) and v.startswith("%"):
                kinds.add("raw")
            elif v is not None:
                kinds.add("other")
        counts[module + "." + name]["+".join(sorted(kinds)) or "void"] += 1

    monitor.register_callback(tool, monitor.events.PY_RETURN, returned)
    monitor.set_events(tool, monitor.events.PY_RETURN)
    try:
        status = pytest.main(["-q", "tests/dialects", "tests/codegen", "-rs", "--tb=short"])
    finally:
        monitor.set_events(tool, 0)
        monitor.register_callback(tool, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(tool)
    if status == 0:
        path.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n")
    return status


def calls(node):
    return [ast.unparse(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)]


def inventory():
    """Follow file-local helper calls. Evidence includes conditional and nested calls."""
    checks = {"check_operands", "unpack_operands", "region_operands", "operand_list", "asm.check_access", "check_access",
              "asm.check_allocation", "asm.check_output_shape",
              "asm.check_alignment", "asm.memref_metadata"}
    rows = {}
    for file in sorted(DIALECTS.glob("*.py")):
        tree = ast.parse(file.read_text(), str(file))
        functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
        for cls in (c for c in tree.body if isinstance(c, ast.ClassDef)):
            for method in cls.body:
                if isinstance(method, ast.FunctionDef):
                    functions[f"{cls.name}.{method.name}"] = method
        module = importlib.import_module(f"aic.core.dialects.{file.stem}")
        for name, obj in inspect.getmembers(module, inspect.isfunction):
            if name.startswith("_") or obj.__module__ != module.__name__ or name in functions:
                continue
            # Generated NVVM special-register builders share two nested definitions.
            matches = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                       and f.lineno == obj.__code__.co_firstlineno]
            if len(matches) != 1:
                raise RuntimeError(f"Cannot locate {name} in {file}")
            functions[name] = matches[0]
        edges = {name: set(calls(f)) for name, f in functions.items()}
        for name, fn in functions.items():
            if fn.name.startswith("_"):
                continue
            reachable = set(edges[name])
            todo = list(reachable)
            while todo:
                target = todo.pop()
                new = edges.get(target, set()) - reachable
                todo.extend(new)
                reachable.update(new)
            kind = "method" if "." in name else "utility"
            if name == "on":
                kind = "binding"
            elif fn.args.args and fn.args.args[0].arg == "builder":
                kind = "builder"
            evidence = sorted(checks & reachable)
            typed = sorted({"Value", "typed_results"} & reachable)
            key = f"{file.stem}.{name}"
            rows[key] = [kind, f"{file.name}:{fn.lineno}", ",".join(evidence) or "-", ",".join(typed) or "-",
                         ",".join(sorted(edges[name] & functions.keys())) or "-", ast.unparse(fn.args)]
    return rows


def render():
    lines = ["api\tkind\tlocation\toperand_check_calls\ttyped_result_calls\tlocal_callees\tsignature"]
    lines.extend("\t".join([key, *data]) for key, data in inventory().items())
    return "\n".join(lines) + "\n"


def operand_stages(trials):
    return ",".join(f"{name}={state}" for name, state in sorted(trials.items())) or "-"


def check_probes(rows, probes):
    """Compare fixtures with the current API and the independently parsed MLIR."""
    builders = {key for key, row in rows.items() if row[0] == "builder"}
    failures = [f"{key}: missing or obsolete fixture" for key in sorted(builders ^ probes.keys())]
    if not builders:
        failures.append("No public builders found")
    for key, record in probes.items():
        if "fixture_error" in record:
            failures.append(f"{key}: {record['fixture_error']}")
            continue
        expected = record["expected"]
        if (not record["ir"] or record["result"] != ("typed" if expected else "void")
                or record["actual"] != expected):
            failures.append(f"{key}: emitted operation or typed results do not match MLIR")
        trials = record["mutations"]
        if trials.keys() != record["types"].keys() or set(trials.values()) - {"builder", "mlir"}:
            failures.append(f"{key}: missing or unexpected operand diagnostics {trials}")
        # These two operations support both integer and floating-point inputs.
        family = record.get("family")
        if key in {"gpu.rotate", "gpu.subgroup_reduce"}:
            if family != "mlir-pass":
                failures.append(f"{key}: valid alternate signature rejected")
        elif family not in (None, "builder", "mlir", "llvm"):
            failures.append(f"{key}: unexpected alternate signature result {family}")
    if failures:
        sys.exit("\n".join(failures))


def report(rows, observed, probes):
    """Join an explicit trace and probe run. Never read or write repository baselines."""
    check_probes(rows, probes)
    print("api\tlocation\tobserved_returns\tfixture_result\toperand_trials\toperand_stages\t"
          "signature_change\tsignature_diagnostic\tfixture_ir")
    for key, record in sorted(probes.items()):
        trials = record["mutations"]
        print(key, rows[key][1], ",".join(sorted(observed.get(key, {}))) or "-", record["result"],
              len(trials), operand_stages(trials), record.get("family", "-"), record.get("family_error", "-"),
              " ".join(" ".join(record["ir"]).split()), sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", type=Path, help="run dialect and codegen pytest suites and save return counts (Python 3.12+)")
    mode.add_argument("--check", action="store_true", help="run structure checks and all live builder probes")
    mode.add_argument("--check-probes", action="store_true", help="run only builder probes")
    mode.add_argument("--structure", action="store_true", help="verify control flow, SSA, async dependencies, masks and ABI")
    mode.add_argument("--probe", type=Path, help="run builder probes and save JSON for inspection or comparison")
    mode.add_argument("--report", nargs=2, type=Path, metavar=("TRACE", "PROBES"), help="print the joined TSV report")
    args = parser.parse_args()
    if args.trace:
        return trace(args.trace)
    if args.report:
        return report(inventory(), *(json.loads(p.read_text()) for p in args.report))
    if args.check or args.structure or args.check_probes or args.probe:
        from scripts import probe_dialects
        if args.check or args.structure:
            probe_dialects.structure()
        if args.structure:
            return
        rows = inventory()
        results = probe_dialects.probe(rows)
        if args.probe:
            args.probe.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        check_probes(rows, results)
        print(f"{len(results)} builder fixtures verified", file=sys.stderr)
    else:
        print(render(), end="")


if __name__ == "__main__":
    sys.exit(main())
