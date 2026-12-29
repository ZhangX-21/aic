---
name: aic-compiler-design
description: >-
  Design or review AIC compiler interfaces, dependencies and source ownership. Trace FX dispatch to CPU
  or CUDA, check the contracts between Problem, Schedule, Lowering, Codegen, Dialect and Runtime, and
  verify shared fallback and validation rules.
---

# AIC compiler architecture

Start with a real call and concrete inputs. Identify which stage has the information needed to make a decision and which stage verifies it. For a change confined to a formula, fusion pattern or host execution order, use the corresponding skill below.

| Task | Skill |
|---|---|
| Prioritize hotspots from a measured workload | [aic-model-optimize](../aic-model-optimize/SKILL.md) |
| Replace a host call and manage weights, caches, streams and communication | [aic-module](../aic-module/SKILL.md) |
| Select and validate a group of independent operations | [aic-fusion](../aic-fusion/SKILL.md) |
| Add or optimize one operator, including multiple computations inside one composite call | [aic-operator](../aic-operator/SKILL.md) |
| Design GPU schedules and analyze kernel throughput, resource use and memory access | [aic-kernel-optimize](../aic-kernel-optimize/SKILL.md) |
| Look up instruction costs by device or calibrate microbenchmarks | [ptx-instruction-costs](../ptx-instruction-costs/SKILL.md) |

## Trace a call to execution

1. Use the [architecture guide](../../../docs/architecture.md) and [source index](references/files.md) to locate the entry point. Check the actual FX graph, device, partitions and implementation against [compiler dispatch](references/dispatch.md). Distinguish the criteria for choosing a design from the order in which the compiler tries implementations.
2. Check the source of semantics, the complete set of outputs and the original call boundary against the [stage contracts](references/contracts.md). Use [modules and programs](references/module.md) to separate compile-time selection, resource ownership and checks that must run at execution time.
3. Trace one supported case and one nearby negative case through execution. Determine where [fallback remains safe](references/contracts.md#the-original-call-defines-the-fallback-boundary). Propagate execution failures once a write or communication has been submitted.

## Decide where code belongs

Paths below are relative to `aic/`. Check the [source layout and dependencies](references/source-layout.md) first. Reuse implementations in the same layer. Split out code when it owns an independent decision.

### Importer ownership

Keep the FX driver, general categories and shared formulas at the root of `importer/`. Register the actual overload or internal pure function. Follow the [rules for reusing primitives](references/contracts.md#reusing-primitive-computations-in-composite-operators) to separate argument parsing from computation construction. Wrap the outermost operation once. The host retains ownership of the external schema, fake implementation and original call. Test registrations live in `tests/ops/framework/`. Production packages must never import tests.

Group specialized logic in `importer/`, `problems/` and `module/` by component, such as `hca/`, `mla/`, `mhc/` or `mlp/`. Keep variants together. Extract shared definitions before reusing code across components. Never import another component's private implementation. Put framework adapters in `integration/` and shared communication logic in `module/communication/`.

### Problem ownership

Store logical dimensions, operand roles, types, accumulation precision, observable rounding, external layouts, results and side effects in `problems/`. Keep contracts and nested values immutable. Derive properties solely from logical fields. The backend extracts these values from validated IR. A Problem may depend only on the standard library, `aic.core.dtypes`, shared Problems and Problems for the same component. It must never inspect devices, environment variables, tensors, addresses, streams or schedule candidates. Follow [field ownership](references/contracts.md#logical-contracts-and-implementation-boundaries) to distinguish external layout from internal workspace.

### Schedule ownership

`sched/` takes a Problem, a target and explicit options. It selects candidate order, tiling, pipelines and layout strategies. It must never depend on Module, code generators or the runtime. Place each policy according to where it applies.

| Scope | Location |
|---|---|
| Cross-target scheduling IR, options and matrix multiplication geometry | `sched/` and `sched/matmul/` |
| Types and rules shared across NVIDIA targets | `sched/nvgpu/common/` |
| SM100 decisions for a compute family | `matmul/`, `projection/` or `communication/` under `sched/nvgpu/sm100/` |
| A component's role changes the resource budget, partitioning or candidate ranking | The component directory for that architecture. See [projections and MLP](../aic-operator/references/implementation.md#operator-scheduling-by-module) |

### From a physical plan to execution

| Change | Review criteria |
|---|---|
| [Lowering](references/lowering.md) and [BackendPlan](references/backend-plan.md) | Check instruction support, layout, resources, edge tiles and cross-kernel constraints within the family. Reject invalid candidates. Once the plan is fixed, emission and allocation must use the same geometry. |
| [Codegen](references/codegen.md) | Reuse memory access, computation, synchronization and writeback according to the plan. Specify symbols, launch geometry and arguments. Inspect actual callers and inline instructions. |
| [Dialect and IR builder](references/dialect.md) | Callers choose algorithms and types. The dialect preserves operation signatures and arguments. The builder manages SSA, insertion points and region lifetimes. |
| [Target backend](references/source-layout.md#responsibilities-within-the-nvgpu-backend) and [Runtime](references/runtime.md) | Sequence programs, bind devices and addresses, and manage workspaces and streams. Recheck conditions that can change on each call. Cover concurrency and capture. |

## Review and delivery

Select regression tests using the [engineering checks](references/rules.md). For a new implementation or a change to default dispatch, report matches, rejected cases, measurement coverage and gaps under [shared validation](references/validation.md). Update the index when directories or source entry points change.
