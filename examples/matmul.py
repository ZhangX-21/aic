"""Compile a CPU matrix product and save the input and lowered MLIR."""

import argparse
import os
from pathlib import Path
import tempfile

import torch

import aic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path, default=Path(".cache/matmul"),
                        help="Parent directory for per-run IR dumps")
    args = parser.parse_args()
    args.dump_dir.mkdir(parents=True, exist_ok=True)
    # The backend reads these options when aic.aic_backend is first accessed.
    output = Path(tempfile.mkdtemp(prefix="run-", dir=args.dump_dir))
    os.environ["AIC_DUMP_DIR"] = str(output)
    os.environ["AIC_TARGET"] = "cpu"

    torch.manual_seed(0)
    a, b = torch.randn(37, 53), torch.randn(53, 29)
    compiled = torch.compile(torch.mm, backend=aic.aic_backend, fullgraph=True)
    torch.testing.assert_close(compiled(a, b), torch.mm(a, b), rtol=1e-4, atol=1e-5)

    for name in ("0_input.mlir", "1_llvm.mlir"):
        path = output / name
        if not path.is_file():
            raise RuntimeError(f"Missing {name}. Check whether the graph ran eagerly.")
        print(path)


if __name__ == "__main__":
    main()
