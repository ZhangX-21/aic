# Source layout and dependency direction

Assign ownership based on the actual decisions made in the code. First check [existing files and symbols](files.md), follow the [real call chain](dispatch.md) to identify users, then refer to the table below. Maintain existing implementations in place. Avoid empty packages, forwarding layers, and a second registration table.

## Source tree

The repository root retains `README.md`, dependency configuration, `.comate/skills/`, `docs/`, `examples/`, `benchmarks/`, `scripts/`, `tests/`, `third_party/`, and the Python package `aic/`. `import aic` is retained with lazy loading for public entry points. The following paths are relative to the repository root's `aic/`.

```text
aic/
├── __init__.py  backend.py  policy.py       Public API, FX compilation and global policy
├── integration/  module/                   Framework adapters, model state and dependencies across programs
├── importer/  fusion/  problems/            Computation semantics, composition and logical contracts
├── sched/                                  Scheduling IR, options, candidates and cost models
│   ├── poly.py  isl_select.py              ISL dependencies, scheduling and candidate analysis
│   ├── matmul/                             Policies shared by a compute family across architectures
│   └── nvgpu/                              Policies in target.py, common/ and sm100/
├── core/
│   ├── errors.py  dtypes.py  linalg.py     Shared exceptions, scalar types, logical programs and statements
│   ├── implementations.py  semantics.py     Implementation registry and semantic checks
│   ├── contraction.py  statement_lowering.py
│   ├── ir/  dialects/                      SSA, scopes and dialect operations
│   └── codegen/
│       ├── builder.py  constants.py  dtypes.py  layout.py
│       ├── isl_ast.py  statement.py  packing.py  gpu.py
│       ├── cpu/emit.py                     CPU function generation
│       └── nvgpu/                          spec.py, compute families, instructions and architecture-specific code
├── targets/
│   ├── cpu/                                program.py, runtime.py
│   └── nvgpu/                              linalg.py, direct.py, poly.py, program.py, runtime.py
│       ├── attention/  matmul/             Programs, resource binding and empirical tuning by family
│       ├── common/                         Programs and bindings shared across architectures
│       └── sm100/                          Architecture-specific programs and bindings
└── csrc/                                   Native MLIR extension
```

For matrix multiplication, `sched/nvgpu/` chooses tiling and pipelining, `core/codegen/nvgpu/matmul/` binds the physical plan and emits kernels, and `targets/nvgpu/` decides whether to handle the whole graph, sequences kernels and binds actual resources. Poly and Direct can share scheduling and emission within a family. Directory changes must preserve validated device support and default dispatch.

## Responsibilities within the NVGPU backend

Verify ownership based on decisions made per function. The device compilation entry point can invoke runtime binding for the selected product. Scheduling is no longer inferred during the execution phase.

| Location | Responsible Work | Handover Conditions |
|---|---|---|
| `linalg.py` | Preprocess and extract shared logic graph, preserving trusted import information | Direct is not handling it, Poly can continue using the same statement |
| `direct.py` | Direct implementation based on full coverage, handling declines by priority and registration order | The compute family is responsible for parameter contracts, compilation, and resource binding, with specialized strategies assigned to Schedule |
| `poly.py` | Organize alignment, whole-graph selection, per-group mapping, and compilation variants | Build new variants from the original input, invoking emit and binding in the specified order |
| `program.py` | Holds the executable program, organizing input/output, aliasing, temporaries, copies, and launch order | Uses the selected plan and bindings, prohibiting derivation of memory access strategies or rewriting instructions |
| `runtime.py` | Compile, load and bind kernels and manage launch resources and the current stream | Execute the artifact with explicit options. Never reselect a strategy from graph tags. |
| `cuda.py` | CUDA Driver calling conventions, parameter structures, and low-level operations | Not dependent on graphs, scheduling, or computation families |
| Operator family and architecture subdirectories | Implement call contracts, device-specific bindings and multi-stage programs | Codegen owns emitters, physical layouts and PTX argument rules. Schedule owns candidates and costs. |

## Dependency direction

- **Entry points and targets.** `backend.py` calls the target backend, passing semantics, arguments and options. The backend reuses the registry in `core/implementations.py`. Modules may request existing implementations directly. The target backend must never import model modules or call back into the public FX compilation entry point. Never replay the original call after writes or communication.
- **Strategy and Implementation.** Problem adheres to the [logical contract](../SKILL.md#problem-ownership). Schedule reads Problem, options, and device description. Device capabilities are still managed by `sched/nvgpu/target.py`. Schedule does not depend on executable, generator, or Runtime. Device description is distinguished from the compilation execution logic under `targets/`.
- **Artifacts and execution.** The target backend calls the family's compilation entry point and organizes the returned kernels, plans and resources. Keep [Lowering](lowering.md) close to the family's emitter. The emitter consumes only the selected plan. Shared artifact definitions must never import orchestration entry points. Never hide reverse dependencies with function-local imports.
- **Instruction Construction.** Codegen generates operations via Dialect and shared IR Builder. The IR Builder remains independent of specific dialects. Dialects do not depend on operators, device dispatch, or runtime. Caller and builder validation responsibilities are maintained as per [Dialect Contract](dialect.md).
