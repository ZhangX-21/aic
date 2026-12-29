# SM90 migration checks

Current [target eligibility](../../../../../../aic/sched/nvgpu/target.py) does not include H100, and the archive lacks H100 measurement results. This section lists the assumptions that need validation for independent porting tasks.

- If using Warp Group MMA, redesign the protocol for participation in Warp, operand layout, asynchronous completion, and epilogue. Do not use the SM100 TMEM plan.
- Verify TMA transfer with barriers, Cluster occupancy, and task dispatch. Re-obtain bandwidth, compute power, resources, and same-precision library baselines according to actual hardware.
- [Conventional microbenchmarks](../../../../ptx-instruction-costs/references/methodology.md) do not cover WGMMA. Keep unknown terms until calibration, then fit the schedule order with independent tests.
