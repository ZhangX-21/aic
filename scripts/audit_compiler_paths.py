"""Write a reproducible index of compiler entry points and references to stdout.

Run from the repository root. --runtime additionally probes unresolved imports and loads registration modules
in this process only. --review prints the stable reverse index. --check rejects invalid dependencies, imports and registrations.
A reference is a candidate caller, not a call graph proof.
"""

import ast
from collections import Counter, defaultdict
import csv
import importlib
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys


def index():
    files = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "aic/*.py"], text=True).splitlines()
    modules = {path[:-3].replace("/", ".").removesuffix(".__init__"): path for path in files if Path(path).is_file()}
    refs = defaultdict(set)
    registrations = set()
    rows = set()
    for mod, path in modules.items():
        root = ast.parse(Path(path).read_text(), path)
        package = mod if path.endswith("/__init__.py") else mod.rpartition(".")[0]

        def save(kind, node, name, detail=""):
            rows.add((kind, path, node.lineno, name, detail))

        def check_dependency(node, target):
            owner = mod.partition(".")[2].partition(".")[0]
            dependency = ".".join(target.split(".")[:2])
            if (target.partition(".")[0] == "tests"
                    or owner in ("importer", "targets") and dependency in ("aic.module", "aic.integration")
                    or owner in ("core", "sched", "targets") and dependency in (
                        "aic.backend", "aic.aic_backend", "aic.compile_special_regions")
                    or owner in ("core", "sched") and dependency == "aic.targets"
                    or owner == "sched" and target.split(".")[:3] == ["aic", "core", "codegen"]):
                save("dependency-error", node, target)

        save("source", root.body[0] if root.body else ast.Pass(lineno=1), mod)
        for n in ast.walk(root):
            if isinstance(n, ast.Import):
                for a in n.names:
                    check_dependency(n, a.name)
                    refs[a.name].add(path + ":" + str(n.lineno))
                    if a.name.startswith("aic.") and a.name not in modules and not any(
                            key.startswith(a.name + ".") for key in modules):
                        save("missing-module", n, a.name)
            if isinstance(n, ast.ImportFrom):
                base = importlib.util.resolve_name("." * n.level + (n.module or ""), package)
                targets = [base] if n.module else [base + "." + a.name for a in n.names]
                for target in targets:
                    if (
                        target.startswith("aic.")
                        and target not in modules
                        and not any(key.startswith(target + ".") for key in modules)
                    ):
                        save("missing-module", n, target)
                for a in n.names:
                    check_dependency(n, base + "." + a.name)
                    refs[base + "." + a.name].add(path + ":" + str(n.lineno))
                refs[base].add(path + ":" + str(n.lineno))
            if isinstance(n, ast.Call):
                fn = ast.unparse(n.func)
                if fn == "implementations.bind":
                    save("dispatch", n, fn, ast.unparse(n))
                if fn.split(".")[-1] in (
                    "Launcher",
                    "PtxModule",
                    "compile_to_ptx",
                    "compile_module",
                    "compile_kernels",
                    "GpuProgram",
                    "CompiledKernel",
                    "load_kernels",
                    "read_linalg",
                    "import_fx",
                    "compile_cpu",
                    "compile_kernel",
                    "bind_poly",
                    "compile_direct",
                    "compile_fused",
                    "import_fused",
                    "build_gpu_module",
                    "compile_special_regions",
                ):
                    save("call", n, fn)
        for n in root.body:
            if not isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                continue
            save("definition", n, mod + "." + n.name)
            for d in n.decorator_list:
                if not isinstance(d, ast.Call):
                    continue
                fn = ast.unparse(d.func)
                if fn in ("torch.library.custom_op", "custom_op"):
                    name = ast.literal_eval(d.args[0])
                    save("schema", d, name)
                    save("schema-location-error", d, name)
                if fn in ("lower", "register", "fuse", "implementations.register"):
                    save(fn, d, mod + "." + n.name, ast.unparse(d))
                if fn == "implementations.register":
                    registrations.add(mod)
            if n.name.startswith(
                ("match", "_match", "verify_", "check_", "bind", "compile", "import_", "fuse_", "gen_")
            ) or (
                mod.startswith(("aic.importer.", "aic.fusion.", "aic.targets.", "aic.module.",
                                "aic.integration."))
                and not n.name.startswith("_")
            ):
                save("symbol", n, mod + "." + n.name)
    if set(sys.argv).intersection(("--runtime", "--check", "--review")):
        for path in sorted({row[1] for row in rows if row[0] == "missing-module"}):
            name = path[:-3].replace("/", ".")
            try:
                importlib.import_module(name)
            except Exception as exc:
                rows.add(("legacy-import-error", path, 1, name, f"{type(exc).__name__}: {exc}"))
        for mod in sorted(
            registrations | {"aic.fusion.special", "aic.fusion.iteration", "aic.fusion.embedding"}
        ):
            try:
                importlib.import_module(mod)
            except Exception as exc:
                rows.add(("import-error", modules[mod], 1, mod, str(exc)))
        from aic.importer.registry import ATEN
        from aic.core.implementations import implementations
        from aic.fusion.registry import registry

        for target, spec in ATEN.items():
            for fn in (spec.fn, spec.bind):
                if fn:
                    rows.add(
                        (
                            "fx",
                            modules.get(fn.__module__, fn.__module__),
                            fn.__code__.co_firstlineno,
                            (target.__module__ + "." + target.__qualname__
                             if inspect.isfunction(target) or inspect.isbuiltin(target) else str(target)),
                            fn.__qualname__
                            + " "
                            + str(spec.op_kind)
                            + (" bind" if fn is spec.bind else " lower"),
                        )
                    )
        for key, rules in registry._rules.items():
            for name, rule in rules.items():
                wrapper = rule.match
                fn = inspect.getclosurevars(wrapper).nonlocals.get("fn", wrapper)
                rows.add(
                    (
                        "rule",
                        modules[fn.__module__],
                        fn.__code__.co_firstlineno,
                        name,
                        str((int(key[0]), *key[1:], rule.pattern)),
                    )
                )
        for key, bucket in implementations._entries.items():
            for _, fn, _, _ in bucket.values():
                rows.add(("bound", modules[fn.__module__], fn.__code__.co_firstlineno, fn.__name__, str(key)))
        declared = {
            (
                path,
                name.rsplit(".", 1)[-1],
                ast.literal_eval(call.args[0]),
                next(ast.literal_eval(k.value) for k in call.keywords if k.arg == "backend"),
                next(ast.literal_eval(k.value) for k in call.keywords if k.arg == "route"),
            )
            for kind, path, _, name, detail in rows
            if kind == "implementations.register"
            for call in [ast.parse(detail, mode="eval").body]
        }
        loaded = {
            (path, name, *key)
            for kind, path, _, name, detail in rows
            if kind == "bound"
            for key in [ast.literal_eval(detail)]
        }
        for item in declared ^ loaded:
            rows.add(("registration-difference", item[0], 1, item[1], str(item[2:])))
    return rows, refs


def review(rows):
    """Index each file, matcher, producer, registration, dispatch and selected entry call.

    Keep multiplicities but ignore line shifts. A deletion must be reviewed too.
    """
    entries = defaultdict(list)
    for kind, path, _, name, detail in sorted(rows):
        if kind == "source":
            entries[path]
            continue
        if kind == "symbol":
            name = name.split(".")[-1]
        elif kind == "definition" and name.split(".")[-1].startswith(("_verify", "_prove", "_matches")):
            name = name.split(".")[-1]
        elif kind not in ("rule", "fx", "bound", "dispatch", "call", "schema"):
            continue
        entries[path].append(" ".join(filter(None, (kind, name, detail))))
    return "".join(path + "\t" + (" | ".join(sorted(items)) or "source") + "\n" for path, items in sorted(entries.items()))


if __name__ == "__main__":
    from contextlib import redirect_stdout

    with redirect_stdout(sys.stderr):
        rows, refs = index()
    if "--check" in sys.argv:
        errors = sorted(row for row in rows if row[0].endswith(("-error", "-difference", "missing-module")))
        for row in errors:
            print(row, file=sys.stderr)
        sys.exit(int(bool(errors)))
    if "--review" in sys.argv:
        sys.stdout.write(review(rows))
        sys.exit(0)
    out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    out.writerow(["type", "file", "line", "symbol", "detail", "import_references"])
    for row in sorted(rows):
        out.writerow([*row, ",".join(sorted(refs[row[3]]))])
    print(dict(sorted(Counter(r[0] for r in rows).items())), file=sys.stderr)
