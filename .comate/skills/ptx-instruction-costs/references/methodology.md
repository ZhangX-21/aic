# Instruction microbenchmarks and calibration

Run from the repository root, first select an idle CUDA device. Depends on PyTorch, real CUDA driver, and target toolchain. Record actual card, driver, tool version, frequency, power, and concurrent load. The original archive normalizes the local SM100 device alias to SM100, preserving the numerical value.

## General instructions and memory

[run_all.py](../scripts/run_all.py) retrieves the actual architecture of visible device 0. It requires sufficient space to accommodate a 2 GiB working set and other allocations. Shared memory tests need at least 152 KiB per block. Use `--quick` to shorten arithmetic loops. Remove the parameter for formal measurements. Set `CUDA_BIN` to the directory containing ptxas and cuobjdump when the toolchain is not in the default location.

```bash
ptx=.comate/skills/ptx-instruction-costs
out=$(mktemp -d)
python "$ptx/scripts/run_all.py" --quick --output "$out/sample.json"
python "$ptx/scripts/to_markdown.py" "$out/sample.json" > "$out/report.md"
```

The [report generator](../scripts/to_markdown.py) can also read archived data offline. Pipeline annotations apply only to the historical A100 setup. For other architectures, check paired experiments first. The [driver wrapper](../scripts/common/gpu_ptx.py) loads PTX for driver JIT execution. Use SASS histograms from offline ptxas for diagnosis only. Verify whether both compilation paths agree.

- The [arithmetic and MMA benchmarks](../scripts/alu/alu_bench.py) aim to run one block of 32 warps per SM. Check `sms_distinct`. Eight independent register chains measure throughput. One chain per warp measures dependency latency. Compute `warp_instr_per_clk_sm = warps × operations per thread / cycles`. Multiply by 32 for thread-level operations per SM per cycle. Count operations in units of the PTX sequence under test.
- The [pipeline contention test](../scripts/alu/pipes_bench.py) measures A, B and interleaved A+B separately. Compare with `max(T_A,T_B)` and `T_A+T_B`. If these bounds are close, the result cannot distinguish independent execution from contention. Check heuristic labels against actual instructions and dependencies.
- The [memory benchmarks](../scripts/memory/mem_ptx.py) measure shared memory dependency chains, strides and vector widths separately. Global pointer chasing uses 16 KiB, 16 MiB and 1 GiB, including address calculations and possible TLB costs. Streaming reads use 8 MiB, 32 MiB and 2 GiB. Verify the cache level against device capacities and counters. Bandwidth per cycle uses the FFMA clock estimate. Prefer raw GB/s when comparing workloads.

## SM100 benchmarks

The [build script](../scripts/sm100/build_blackwell.sh) uses the [generator](../scripts/sm100/gen_tmem_ops.py) to create TMEM wrappers in a new directory and compiles for `sm_100a`. Check device and toolchain compatibility first. Run each program independently, check for CUDA errors, timeouts and anomalous values, and retain the raw output.

```bash
ptx=.comate/skills/ptx-instruction-costs
out=$(mktemp -d)
bash "$ptx/scripts/sm100/build_blackwell.sh" "$out/bin"
for bench in blackwell_bench tma_bench mma_sync_throughput; do
    "$out/bin/$bench" > "$out/$bench.txt"
done
for mode in occ barrier dsmem pair_mma tmem_a ws sp multicast tma_store misc clc; do
    "$out/bin/cluster_bench" "$mode" > "$out/$mode.txt"
done
```

[Tensor Core, TMEM and conversion](../scripts/sm100/blackwell_bench.cu), [TMA](../scripts/sm100/tma_bench.cu), [cluster](../scripts/sm100/cluster_bench.cu) and [legacy MMA](../scripts/sm100/mma_sync_throughput.cu) benchmarks use different thread counts and timing scopes. The default cluster run covers only occupancy, barriers and distributed shared memory. If any block times out, discard that launch's samples. Check descriptors, participants, transaction bytes and wait phases first. Match size, operand sources and concurrency depth against the [historical table](measured-b200.md). Use CUDA timing prototypes only for calibration. Build AIC kernels according to [code generation rules](../../aic-compiler-design/references/codegen.md).

## Artifacts found and fixed while building the benchmarks

Each of these produced absurd numbers until it was fixed, so check for them first when extending:

- Register names that collide with special registers (`%tid`, `%smid`) are rejected by ptxas.
- ptxas folds `rcp(rcp(x))` to `x`; the benchmark pairs `rcp` with an FFMA to defeat it.
- `div.rn.f32` measured 62 cycles per warp instruction on the first chain, whose values drifted to inf or zero (repeated differences grow exponentially), and 17 cycles once the operands stayed near 1. Software divide and sqrt sequences branch to a slow path for special values, so benchmark them on representative data.
- Only the first chain was kept live for FP64 `mma`, so the others were deleted; every accumulator must feed the stored result. The same applies to the upper half of 64-bit values.
- Identical initial values in several accumulators let ptxas merge the chains.
- Loads whose destination is overwritten before use are removed even when `volatile`; use distinct destinations.
- A working set that fits in L1 gives L1 bandwidth, not L2 bandwidth; size the buffer above `L1 size x SMs` and below the L2 size to measure L2.
