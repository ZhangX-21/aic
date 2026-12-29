# Fusion validation

Follow the [shared validation](../../aic-compiler-design/references/validation.md) to determine the support level, matching conditions, and shared regression. Provide the following evidence for each combination.

| Check phase | Required evidence | Common misjudgments |
|---|---|---|
| Semantics and grouping | Original FX with independent Region, Root, member order, input mapping, visible outputs, and negative case | Only verifying kind to determine computation equivalence |
| Selection and binding | Conflict resolution order, eligibility criteria, rejection stage, Program and final emitter | Treating successful grouping as proof that a specialized kernel ran |
| Execution and fallback | Numerical discrepancy, state updates, original call count, auxiliary kernels and copies | Count framework fallback as a successful compilation |
| Performance | Original model baseline, executable non-fused combinations, fusion candidates, compare cold and hot variations on the same device and input | Only compare split versions, ignore existing fusion libraries |

## Minimal verification commands

From the repository root, prepare the environment according to the [build guide](../../../../README.md#build-from-source). Check the reason for skipping. MLIR Python bindings and the computation dialect are required. Execution examples need a compatible GPU.

```bash
source scripts/env.sh
python -m pytest -q -rs tests/codegen/test_fusion_registry.py tests/codegen/test_fusion_candidates.py \
  tests/codegen/test_compute_regions.py tests/codegen/test_operator_regions.py tests/codegen/test_row_contracts.py \
  tests/codegen/test_hc_regions.py tests/codegen/test_hca_input.py tests/codegen/test_indexer_k_fusion.py \
  tests/codegen/test_indexer_q_fusion.py tests/codegen/test_indexer_k.py tests/codegen/test_indexer_q.py \
  tests/codegen/test_group_quant.py
```

[Compute Region test](../../../../tests/codegen/test_compute_regions.py) checks members and statements in `test_iteration_rules`. It compiles small graphs and compares CUDA results for `test_poly_execution_with_groups`. [Original boundary test](../../../../tests/codegen/test_operator_regions.py) checks addmm and suffix fallback. P0 also checks [special cases](examples/indexer.md). These test cases do not measure model gains.

## Reproduce three general cases

Set `AIC_FUSE=1`, `AIC_MLIR_PRE=0`, `AIC_COMPILE_MODE=auto`, and run the following Python code. Use CPU tensors to check CUDA import and dispatch logic, without launching GPU kernels.

```python
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from aic.importer import import_fx
from aic.importer.driver import ImportTrace
from aic.targets.nvgpu.linalg import read_linalg

x, w, b = torch.ones(256, 4096), torch.ones(4096, 256), torch.ones(256)
y, v = torch.ones(1024, 4096), torch.ones(4096)
cases = [
    (lambda x, w, b: (x @ w + b).relu(), (x, w, b), "matmul", ("matmul", "add", "relu"), 0),
    (lambda y, v: (y * v).sum(-1).relu(), (y, v), "sum", ("mul", "sum", "relu"), 1),
    (lambda y, v: (y + v).abs().neg(), (y, v), "elementwise", ("add", "abs", "neg"), 0),
]
for fn, args, kind, members, root in cases:
    trace = ImportTrace()
    text, _ = import_fx(make_fx(fn)(*args), args, strided=True, compute_regions=True, trace=trace)
    before = read_linalg(text)
    after = read_linalg(text, fuse_special=True, trace=trace)
    group, = after.groups
    candidate, = trace.candidates
    assert candidate.root == root and candidate.positions == (0, 1, 2)
    assert group.kind == kind and tuple(op.kind for op in group.children) == members
    assert before.stmts == after.stmts
    print(candidate, len(after.stmts))
```

Three original positions are all `(0, 1, 2)`. P2's root is the middle sum. The printed number is the count of flat statements. After changing the external user, recheck `after.groups` without reusing the single-group assertion.

## Check CUDA results against a reference

When a compatible GPU is available, set `AIC_COMPUTE_REGIONS=1` and `AIC_TF32=0` before launching Python, using the above environment and `cases`, then run the following code. Directly call the internal `_compile` to easily detect whole-graph compilation rejection. Construct FP32 inputs with bounded small integers to avoid mixing floating-point reduction order differences into this check.

```python
from aic.backend import _compile

torch.manual_seed(0)
for fn, args, kind, _, _ in cases:
    inputs = tuple(torch.randint(-2, 3, x.shape, device="cuda").float() for x in args)
    graph = make_fx(lambda *xs: (fn(*xs),))(*inputs)
    run = _compile(graph, inputs)
    assert run is not None, kind
    result, = run(*inputs)
    torch.testing.assert_close(result, fn(*inputs), atol=0, rtol=0)
    print(kind, result.shape)
```

If the target is not supported, record the device, failed stage, and actual fallback. Also check at runtime whether the original call is resumed. Normally, float inputs should be checked against the operator's tolerance. Also separately check non-finite values and rounding boundaries.

## Isolate the benefit of fusion

Use the [performance model](../../aic-kernel-optimize/references/performance-model.md) to estimate the scheme uniformly. Record measured results according to [hardware validation](../../aic-kernel-optimize/references/validation.md). Runnable examples are available in [Bias and ReLU](../../aic-kernel-optimize/references/examples/matmul-epilogue.md).

- Compare the original model implementation, executable non-fused combinations, and target candidates, retaining the same TF32 and fast math options. `AIC_FUSE=0` affects multiple paths and cannot disable the target rule individually when attributing limitations.
- Verify the shape, type, and lifetime of temporary tensors. When single consumer intermediates are completely eliminated, logical read-write savings are approximately elements × bytes × 2. Also account for recomputation, Split-K merging, workspace, and auxiliary kernels. Actual DRAM traffic is also affected by caching.
- Switch additional users, adjacent layouts, and tail blocks. Verify grouping, execution, and fallback for each input. Use Profiler to check actual writebacks, copies, and synchronization. Identify register spills or concurrency window loss. Add [module validation](../../aic-module/references/validation.md) when visible state is involved.
