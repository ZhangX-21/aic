# Trace a call to the device

From the repository root, prepare the environment according to the [environment and index](../../aic-compiler-design/references/rules.md#environment-and-source-index). For each compilation, set an independent `AIC_DUMP_DIR` before importing AIC, recording the target, actual device, environment overrides, and cache state.

1. Compare FX, input MLIR, grouping, bound plans, and full output. Use PyTorch Profiler or Nsight Systems to correlate actual launch, streams, replay, copy, and gaps by timeline. Locate multiple kernels separately. Separate initialization, compilation, tuning candidates, and steady state.
2. Select the actual output from the current directory. Common paths include `kernels.ptx`. For FP8 programs, save `fp8_gemm.ptx`, `fp8_gemm.sched.mlir`, and `fp8_gemm.select.txt`. If the runtime loads an existing cubin, run `cuobjdump -sass` on that file first.
3. Use the [offline check script](../scripts/inspect_ptx.py) to read the target from PTX's `.target`, save the tool version, resource report, reassembled cubin, and SASS. Offline results cannot confirm that the driver JIT or the actually loaded binary are the same.

```bash
out=$(mktemp -d)
python .comate/skills/aic-operator/scripts/operator_cases.py rmsnorm --cuda --dump "$out/rms"
python .comate/skills/aic-kernel-optimize/scripts/inspect_ptx.py "$out/rms/kernels.ptx" --out "$out/asm"
```

## Choose what to measure

| Problem | Prioritize capture | Interpretation limits |
|---|---|---|
| Registers and Occupancy | Registers, stack, and spills in `ptxas.txt`, combined with dynamic shared memory, launch geometry, and actual occupancy | Static resources provide upper bounds. Local memory accesses may also come from explicit local arrays |
| Throughput and latency | Nsight Compute Speed Of Light, Scheduler and Warp State sections, active and eligible warps, and stall reasons | Correlate stalls with dependent instructions and controlled experiments. Low occupancy alone cannot establish a bottleneck. |
| Layered traffic | Collect separately from DRAM, L2, per-request sector, shared memory wavefront, and conflicts | Compare reads and writes within the same layer. Vector instructions can naturally include multiple transactions |
| Instruction | Check the actual width, MMA, synchronization, and transformation in `sass.txt`, refer to [cost table](../../ptx-instruction-costs/SKILL.md) if necessary | Static occurrence count excluding loop and predicate information |

Use `ncu --list-sections` and `ncu --query-metrics` to confirm available metrics on the host. Follow the measured symbols to constrain the target and call order. Profiling and replay may alter caching and concurrency, so run timing without profiling independently. Record unmeasured items when counter permissions are missing, using controlled variables and actual events to preserve verifiable conclusions. When races or out-of-bounds accesses are found, first narrow down the reproduction, then select Compute Sanitizer's memcheck, racecheck, synccheck, or initcheck based on the issue.
