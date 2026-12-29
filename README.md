# AIC

**AIC (AI Compiler / AI Code)** is an AI compiler driven by large language models and designed to improve continuously. Its optimization loop analyzes computation graphs to identify recurring patterns, fuses compatible operators, and automatically generates high-performance GPU kernels.

To develop AIC with a coding agent, start with the [module development prompt](.comate/prompts/module-develop.md). It helps the agent choose the [AIC skills](.comate/skills/) needed to support new modules, fix regressions or optimize measured bottlenecks.

<details>
<summary>From an SGLang benchmark to an optimized module</summary>

Benchmark prefill and decode separately. Use [aic-model-optimize](.comate/skills/aic-model-optimize/SKILL.md) to identify where a change could save the most time on the critical path. When the host wraps MoE or MLA in a custom operator, the outer FX graph shows a single call. Use [aic-module](.comate/skills/aic-module/SKILL.md) to resolve that call and derive its internal shapes. Before choosing an implementation, [estimate compute and memory costs](.comate/skills/aic-kernel-optimize/references/performance-model.md) on the target GPU.

For example, suppose MLA offers the largest potential reduction in decode latency. Replace `{{MODULE_TASK}}` with the request below and include paths to the matching benchmark results, FX dump and model configuration.

```text
Reduce MLA decode latency on SM100 for the supplied workload. Identify the
sglang.module_attention.default calls that resolve to MLA. Derive the
per-rank operator shapes from FX metadata, layer weights and runtime state.

Before coding, use Roofline estimates and the stream timeline to compare
reuse, fusion and specialized kernels for the shapes that matter most.
Choose one change and explain how it could shorten the full MLA call.

Implement the change. Verify AIC execution, outputs, KV cache updates and
fallback. Compare measured kernel time with the estimate, then check full
MLA latency and decode step time on the same workload.
```

Leave `{{EVALUATOR_FEEDBACK}}` empty on the first run and give the completed prompt to a coding agent at the repository root. In a recursive self-improvement (RSI) workflow, the external evaluator supplies results for subsequent runs and the controller selects revisions. See the [SGLang workflow](.comate/skills/aic-model-optimize/references/examples/sglang-modules.md) for graph capture, shape analysis and performance checks.

</details>

[Build from source](#build-from-source) · [Run on CPU](#run-on-cpu) · [Inspect the IR](#inspect-the-ir) · [CUDA](#run-on-nvidia-gpus) · [Configuration](#configuration) · [Architecture](docs/architecture.md) · [中文编译指南](docs/build.zh-CN.md)

## A first program

After [building and activating AIC](#build-from-source), pass `aic.aic_backend` to PyTorch. On the first call, AIC tries to compile the graph or its supported regions.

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

In the example above, PyTorch's `torch.compile` passes an FX graph and example inputs to `aic.aic_backend`. AIC compiles supported regions of the graph for CPUs or NVIDIA GPUs.

```text
PyTorch → torch.compile → ATen FX → MLIR Linalg
                                      ├── CPU     → baseline or Poly → LLVM → execution engine
                                      └── NVIDIA  → Direct or Poly   → NVPTX → CUDA kernels
```

The importer represents tensor operations in MLIR Linalg. Fusion groups compatible operations. The polyhedral scheduler uses isl to analyze dependencies and schedule loop nests. The GPU backend can also select specialized implementations for patterns such as matrix multiplication. Both paths share the same logical representation.

<details>
<summary>How Direct and Poly share NVIDIA matrix multiplication kernels</summary>

![Direct and Poly share scheduling, lowering and code generation before packaging kernels for the CUDA runtime.](docs/images/operator-architecture.svg)

</details>

| Target | Examples | Limits |
| --- | --- | --- |
| CPU | [FP32 arithmetic, broadcasting, matrix multiplication and MLP](tests/test_m0.py) | The CPU backend skips graphs with BF16 or FP8 E4M3FN inputs or outputs. |
| NVIDIA GPU | FP32 matrix multiplication and [RMSNorm in FP32, FP16 and BF16](tests/codegen/test_linalg_entry.py) | Compute capabilities 10.0 and 10.3. Some specialized decode kernels require 10.0. |

Operator, precision, and shape support vary by target. The [module](aic/module/) and [integration](aic/integration/) packages include optional model and framework adapters. They can require specific external operator schemas, distributed resources, and compatible SGLang interfaces. The CPU examples run without SGLang.

## Build from source

Clone the repository with Git on Linux so the build can initialize its LLVM submodule. Run the commands below in Bash from the repository root. You need Git, a C++17 compiler, Python development headers, and several gigabytes of free space for LLVM sources and build products. A CPU build needs no GPU.

### 1. Set up Python

AIC requires PyTorch 2.11 or newer. Python 3.12 is recommended. If you already have a compatible environment, activate it and skip the first two commands. For CUDA, install the matching CUDA build of PyTorch before running the last command.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) includes PyTorch, islpy, CMake, Ninja, and the dependencies of the MLIR Python bindings.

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

**A `PASS` only checks numerical agreement.** All four checks can pass even if PyTorch runs the entire graph eagerly. Use the [IR example](#inspect-the-ir) to verify CPU compilation.

## Inspect the IR

Compare the same FP32 matrix product under two CPU schedules.

```bash
AIC_SCHEDULE=base python examples/matmul.py --dump-dir .cache/base
AIC_SCHEDULE=poly python examples/matmul.py --dump-dir .cache/poly
```

Each run checks the numerical result and prints the paths of two files in a fresh directory. The example fails if either file is missing. Look for `llvm.func` in both copies of `1_llvm.mlir`.

To see which schedule ran, inspect `0_input.mlir`. Expect `linalg.matmul` with `base` and `scf.for` with `poly`. If Poly cannot schedule a graph, AIC prints the reason and uses the baseline schedule.

Read the [architecture guide](docs/architecture.md) to follow this example through the importer, scheduler, code generator and runtime.

## Run on NVIDIA GPUs

Use a supported device, CUDA-enabled PyTorch, a compatible NVIDIA driver, and a CUDA toolkit with PTX 8.8 support. Make the toolkit binaries and driver libraries visible to the shell. Check the device before running the smoke test.

```bash
(
  set -e
  python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())'
  mkdir -p .cache
  dump=$(mktemp -d .cache/gpu.XXXXXX)
  echo "GPU dump directory: $dump"
  AIC_TARGET=cuda AIC_TEST_DEVICE=cuda AIC_DUMP_DIR="$dump" python tests/test_m0.py
  for file in gpu_kernels.mlir kernels.ptx; do
    test -s "$dump/$file" || { echo "Missing or empty $dump/$file" >&2; exit 1; }
  done
)
```

The fresh directory prevents old files from passing the check. The two files confirm that AIC generated GPU code for at least one graph. Later graphs can overwrite earlier dumps within the same run.

## Configuration

Set these variables before starting Python. The [backend](aic/backend.py) reads several of them when it first loads.

| Variable | Default | Effect |
| --- | --- | --- |
| `AIC_TARGET` | Input device | Restrict compilation to `cpu` or `cuda`. Tensors stay on their original device. |
| `AIC_TEST_DEVICE` | `cpu` | Select the device for the model and inputs in [the smoke test](tests/test_m0.py). |
| `AIC_SCHEDULE` | `base` | Select CPU baseline lowering or request polyhedral scheduling with `poly`. |
| `AIC_COMPILE_MODE` | `auto` | On CUDA, `auto` and `direct` try Direct first and can fall back to Poly. Set `poly` to skip Direct. |
| `AIC_COMPUTE_REGIONS` | `0` | Set to `1` to preserve supported [operator boundaries](docs/architecture.md#operator-boundaries) for CUDA fusion. |
| `AIC_DUMP_DIR` | Unset | Write MLIR and, on CUDA, PTX to a directory. Use `1` for `.cache/aic_dump`. |
| `AIC_DUMP_FX` | Unset | Write FX graphs to the specified directory. |
| `AIC_EAGER` | Unset | Set to `1` to run the FX graph received by the AIC forward compiler without AIC replacements. Combine with `AIC_DUMP_FX` to inspect the graph. |
| `AIC_EAGER_OPS` | Unset | Keep selected operations in PyTorch eager mode, for example `aten.mm,aten.addmm`. |

## Tests and benchmarks

Run these commands from a Git checkout after a full build. The dialect tests and audit use `build/bin/mlir-translate` and `build/bin/opt`. The tests also read generated headers under `build/tools/mlir/include/`.

```bash
python -m pip install 'pytest>=9'
python -m pytest -q -rs tests
python scripts/audit_compiler_paths.py --check
python scripts/audit_dialects.py --check
python benchmarks/cpu_matmul.py --size 128
```

Some tests require a supported GPU, multiple GPUs or optional framework packages. The `-rs` flag lists the reasons for skipped tests. The [CPU benchmark](benchmarks/cpu_matmul.py) checks the generated IR and result before timing warm calls on one thread. See [CONTRIBUTING.md](CONTRIBUTING.md) for regression and performance checks.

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
