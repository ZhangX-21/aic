# SM80 reference data

[Target Definition](../../../../../../aic/sched/nvgpu/target.py) retains the A100 offline resource model. The current GPU entry does not accept SM80. Historical A100 samples have 108 SMs. The scheduling model uses 163 KiB per CTA and 164 KiB per SM for shared memory. Use [A100 measured data](../../../../ptx-instruction-costs/references/measured-a100.md) to check instructions and memory accesses.

Historical GEMM implementations used warp-level `mma.sync`, register operands and `cp.async`. In the same TF32 4096³ experiment, two pipeline stages reduced load stalls, but a third increased shared memory use and reduced occupancy. See the [historical cost comparison](../../../../ptx-instruction-costs/references/cost-model.md). For SM100, reevaluate the grid, access paths, clocks and instruction throughput.
