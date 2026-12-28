# AIC

AIC is an experimental `torch.compile` backend that turns PyTorch tensor programs into native CPU code and NVIDIA GPU kernels. It represents tensor operations in MLIR Linalg and uses isl to analyze dependencies and schedule loop nests.

[Build from source](#build-from-source) · [Run on CPU](#run-on-cpu) · [Inspect the IR](#inspect-the-ir) · [CUDA](#run-on-nvidia-gpus) · [Architecture](docs/architecture.md) · [中文编译指南](docs/build.zh-CN.md)

## A first program

Pass `aic.aic_backend` to PyTorch. The first call compiles the function for the input tensors.

```python
import torch
import aic


def f(x, y):
    return torch.relu(x * y + x - y)


x, y = torch.randn(32, 48), torch.randn(32, 48)
compiled = torch.compile(f, backend=aic.aic_backend)
torch.testing.assert_close(compiled(x, y), f(x, y))
```

This [example](examples/quickstart.py) runs on a CPU. Unsupported operations can run in PyTorch eager mode. The [matrix multiplication example](examples/matmul.py) shows how to check that AIC produced compiled code.

## How it works

```text
PyTorch → torch.compile → ATen FX → MLIR Linalg
                                      ├── CPU     → baseline or Poly → LLVM → execution engine
                                      └── NVIDIA  → Direct or Poly   → NVPTX → CUDA kernels
```

The importer defines the computation. Fusion groups compatible operations. The polyhedral scheduler derives iteration domains and access relations from Linalg. The GPU backend can also select specialized implementations for patterns such as matrix multiplication. Both paths share the same logical representation.

| Target | Scope |
| --- | --- |
| CPU | Baseline MLIR lowering and optional polyhedral scheduling. Start with the FP32 examples below. |
| NVIDIA GPU | Compute capabilities 10.0 and 10.3. Some specialized decode kernels require 10.0. |

Operator, precision, and shape support vary by target. The [module](aic/module/) and [integration](aic/integration/) packages include optional model and framework adapters. They can require specific external operator schemas, distributed resources, and compatible SGLang interfaces. The CPU examples run without SGLang.

## Build from source

Clone the repository with Git on Linux so the build can initialize its LLVM submodule. Run the commands below in Bash from the repository root. You need Git, a C++17 compiler, Python development headers, and several gigabytes of free space for LLVM sources and build products. A CPU build needs no GPU.

### 1. Set up Python

Python 3.12 is recommended. If you already have a compatible PyTorch environment, activate it and start at the dependency installation step.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) includes PyTorch, islpy, CMake, Ninja, and the dependencies of the MLIR Python bindings. For CUDA, install the PyTorch build for your platform before installing the remaining dependencies.

### 2. Build LLVM, MLIR and the AIC dialect

```bash
JOBS=4 PYTHON="$(command -v python)" bash scripts/build_mlir.sh
```

The [build script](scripts/build_mlir.sh) initializes the [LLVM submodule](third_party/llvm-project) at `8bf87b80`, configures the host and NVPTX targets, builds shared MLIR libraries and Python bindings, and compiles [the AIC dialect extension](aic/csrc/). The first build is the longest. Reduce `JOBS` on machines with limited RAM.

| Command | Use |
| --- | --- |
| `bash scripts/build_mlir.sh --configure-only` | Check CMake configuration before starting compilation. |
| `bash scripts/build_mlir.sh --no-fetch` | Build with LLVM sources already present under `third_party/llvm-project/`. |
| `bash scripts/build_mlir.sh --compute-only` | Rebuild just the native extension after editing `AIC.td` or `AIC.cpp`. |

### 3. Activate and verify

Run `source scripts/env.sh` in every new shell after activating the same Python environment. This sets `PYTHONPATH` and `AIC_MLIR_RUNTIME_LIBS` for the local build.

```bash
source scripts/env.sh
python - <<'PY'
from mlir import ir
from aic.core.dialects.compute import register_dialect

with ir.Context() as ctx:
    register_dialect(ctx)
    assert ctx.is_registered_operation("aic.compute")
    assert ctx.is_registered_operation("aic.yield")
print("AIC dialect registered")
PY
```

## Run on CPU

```bash
python examples/quickstart.py
AIC_TARGET=cpu AIC_TEST_DEVICE=cpu AIC_SCHEDULE=poly python tests/test_m0.py
```

The example prints `The result matches PyTorch eager execution.` The smoke test reports `PASS` for elementwise arithmetic, broadcast addition, matrix multiplication and a two-layer neural network.

## Inspect the IR

Compare the same FP32 matrix product under two CPU schedules.

```bash
AIC_SCHEDULE=base python examples/matmul.py --dump-dir .cache/base
AIC_SCHEDULE=poly python examples/matmul.py --dump-dir .cache/poly
```

Each run prints the paths of two files in a fresh directory. In `0_input.mlir`, look for `linalg.matmul` with the baseline schedule and `scf.for` with the polyhedral schedule. In `1_llvm.mlir`, look for `llvm.func` after lowering. The example checks the numerical result and fails if either file is missing.

Read the [architecture guide](docs/architecture.md) to follow this example through the importer, scheduler, code generator and runtime.

## Run on NVIDIA GPUs

Use a supported device, CUDA-enabled PyTorch, a compatible NVIDIA driver, and a CUDA toolkit with PTX 8.8 support. Make the toolkit binaries and driver libraries visible to the shell. Check the device before running the smoke test.

```bash
python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
AIC_TARGET=cuda AIC_TEST_DEVICE=cuda AIC_DUMP_DIR=.cache/gpu python tests/test_m0.py
```

Inspect `.cache/gpu/gpu_kernels.mlir` and `.cache/gpu/kernels.ptx` for the generated GPU code. Later graphs can overwrite files in the same directory.

Without `AIC_TARGET`, AIC follows the input tensors. Setting the target restricts compilation to that device type. It does not move tensors between devices.

## Tests and benchmarks

```bash
python -m pip install 'pytest>=9'
python -m pytest -q tests
python scripts/audit_compiler_paths.py --check
python scripts/audit_dialects.py --check
python benchmarks/cpu_matmul.py --size 128
```

Some tests require multiple GPUs or optional framework packages. Run pytest with `-rs` to list the reasons for skipped tests. The [CPU benchmark](benchmarks/cpu_matmul.py) checks the generated IR and result before timing warm calls on one thread. See [CONTRIBUTING.md](CONTRIBUTING.md) for regression and performance checks.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| CMake is too old | Run `cmake --version` in the activated environment. Select CMake 3.20 or newer with `CMAKE=/path/to/cmake bash scripts/build_mlir.sh`. |
| `No module named mlir` | Complete the build and run `source scripts/env.sh` in the current shell. |
| `_aic_compute` fails to load | Check the active Python interpreter and rebuild the extension with `--compute-only` using the original MLIR build. |
| The checkout moved or Python changed | Move the old `build/` directory aside and rerun the full build. CMake stores absolute paths and the Python ABI is specific to the build. |
| An operation falls back to eager | Check its shape, dtype and target. Use the IR example to verify the toolchain independently. |

## License

A project license has not yet been selected. Third-party components retain their own licenses.
