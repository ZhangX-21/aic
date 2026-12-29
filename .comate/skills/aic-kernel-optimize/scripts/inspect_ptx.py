"""Assemble a PTX dump offline. Preserve the input and save diagnostics and SASS."""
import argparse
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    source = args.ptx.read_text()
    match = re.search(r"^\s*\.target\s+(sm_\d+[af]?)\b", source, re.M)
    if not match:
        parser.error("Missing or unknown .target in PTX")
    target = match[1]
    args.out.mkdir(parents=True, exist_ok=False)
    cubin = args.out / "offline.cubin"
    cmd = ["ptxas", "-O3", "-v", f"-arch={target}", str(args.ptx.resolve()), "-o", str(cubin)]
    print("Offline comparison only:", target)
    with (args.out / "ptxas.txt").open("w") as log:
        subprocess.run(["ptxas", "--version"], check=True, stdout=log)
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print((args.out / "ptxas.txt").read_text())
    result.check_returncode()
    with (args.out / "sass.txt").open("w") as output:
        subprocess.run(["cuobjdump", "-sass", str(cubin)], stdout=output, check=True)


if __name__ == "__main__":
    main()
