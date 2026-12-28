"""Reject handwritten MLIR in changed AIC generators. Requires only Python and Git."""

import argparse
import ast
import re
import subprocess
import sys

ROOTS = ("aic/core/codegen/", "aic/targets/")
MLIR = re.compile(
    r"(?<![\w.!#])(?:arith|affine|gpu|nvgpu|nvvm|llvm|vector|memref|math|scf|cf|func|linalg|tensor)"
    r"\.(?:[\w.]+|\{\})(?=\s|\(|$|\")"
)
PDL = re.compile(r"\bgriddepcontrol\.(?:(?:wait|launch_dependents)\b|\{\})")


def violations(source: bytes, path: str) -> list[tuple[int, str]]:
    tree = ast.parse(source, filename=path)
    # Skip standalone documentation and inspect each f-string as one instruction.
    skip = {node.value for node in ast.walk(tree) if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)}
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "call_intrinsic" and len(node.args) > 1:
                skip.add(node.args[1])
            if node.func.attr == "w":
                errors.append((node.lineno, "raw .w() emitter: use dialect ops"))
            elif node.func.attr == "op" and node.args and isinstance(node.args[0], (ast.Constant, ast.JoinedStr)):
                errors.append((node.lineno, "pass a dialect callable instead of an op string"))
        if node in skip:
            continue
        if isinstance(node, ast.JoinedStr):
            skip.update(node.values)
            text = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        else:
            continue
        if PDL.search(text):
            errors.append((node.lineno, "use nvvm.griddepcontrol with GridDepActionKind"))
        elif text.startswith("builtin.module(") and "gpu.module(" in text:
            continue  # PassManager pipeline, not kernel IR.
        elif match := MLIR.search(text):
            errors.append((node.lineno, f"raw {match[0]}: construct the op with the shared builder"))
    return sorted(errors, key=lambda item: ("griddepcontrol" not in item[1], item[0]))


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--staged", action="store_true")
    group.add_argument("--range", nargs=2, metavar=("BASE", "HEAD"))
    group.add_argument("--files", nargs="+", help="inspect working tree paths from repository root")
    args = parser.parse_args()
    paths = args.files
    if not paths:
        revisions = ["--cached"] if args.staged else args.range
        names = git("diff", "--no-renames", "--name-only", "--diff-filter=AMT", "-z",
                    *revisions, "--", *ROOTS)
        paths = [p for p in names.decode().split("\0") if p.endswith(".py")]
    failed = False
    for path in paths:
        if args.files:
            with open(path, "rb") as file:
                source = file.read()
        else:
            revision = "" if args.staged else args.range[1]
            source = git("show", f"{revision}:{path}")
        errors = violations(source, path)
        if errors:
            failed = True
            for line, message in errors[:5]:
                print(f"{path}:{line}: {message}", file=sys.stderr)
            if len(errors) > 5:
                print(f"{path}: {len(errors) - 5} more violations", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
