# Contributing to AIC

Start with the [build instructions](README.md) and [architecture guide](docs/architecture.md). Run the following commands from the repository root with the MLIR environment configured.

## Reproduce a problem

Include a small script with synthetic inputs, the expected result, and the observed behavior. Report Python and PyTorch versions, the target device, and any AIC settings used. For CUDA, include the GPU model and toolkit version. Remove private data and machine-specific paths from logs and IR before sharing.

## Check a change

Run the CPU examples and smoke tests to check your environment.

```bash
python examples/quickstart.py
python examples/matmul.py
AIC_TARGET=cpu AIC_TEST_DEVICE=cpu AIC_SCHEDULE=poly python tests/test_m0.py
```

Add a focused regression test for the behavior you changed. With pytest installed, run the compiler suites and check staged code generation changes before committing.

```bash
python -m pytest -q tests/codegen tests/dialects
python scripts/check_codegen.py --staged
```

For performance changes, compare the same inputs and precision on the same hardware. Report compilation time separately from steady-state execution. The [CPU benchmark](benchmarks/cpu_matmul.py) checks a single matrix product, verifies CPU lowering, and measures warm calls including dispatch and output allocation.

```bash
python benchmarks/cpu_matmul.py --size 128
```

## Open a pull request

Explain the user-visible effect and the relevant compiler stage. List the commands you ran, the hardware you tested on and any paths you could not exercise. Include a minimal before-and-after example when changing an interface or generated code.
