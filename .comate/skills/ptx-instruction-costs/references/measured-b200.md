# Measured on B200 (sm_100): new instructions and their cycle costs

The B200 used for these measurements had 152 SMs and compute capability 10.0. The tests ran with CUDA 13.2 and driver 580.159. The clock was about 1.963 GHz under FFMA load and 1.37 GHz under sustained Tensor Core load. The tables use 1.96 GHz only to convert rates to whole-device throughput. See [clocks and baselines](../../aic-kernel-optimize/references/architectures/sm100/baselines.md), [reproduction commands](methodology.md), [raw measurements](../assets/measurements/sm100/b200-new.txt) and [conventional instruction benchmarks](../assets/measurements/sm100/b200-legacy.json). Section 8 reports elapsed times for complete implementations. Do not interpret those times as individual instruction latencies.

How to read: "per SM" rows are for the whole SM (all four sub-partitions), "per warp instruction" is the issue interval. The measurements and the derived estimates are specific to the stated setup. See section 7 for coverage limits.

## 1. Tensor core: `tcgen05.mma` (5th generation)

One thread issues the instruction. Operands A, B come from shared memory, D is in tensor memory (TMEM). `cta_group::1` (one CTA), no swizzle. Cycles are the issue-to-issue interval of back-to-back MMAs, same for 1 and for 152 SMs running.

| kind | M x N x K | SASS | cycles per MMA | FLOP/clk/SM | whole GPU at 1.96 GHz |
|---|---|---|---|---|---|
| f16 / bf16 (f32 acc) | 128x256x16 | UTCHMMA | 128 | 8192 | about 2.4 PFLOP/s |
| f16 | 128x128x16 | UTCHMMA | 64 | 8192 | same |
| f16 | 128x64x16 | UTCHMMA | 47.7 | 5494 | smem bound |
| f16 | 128x32x16 | UTCHMMA | 45.4 | 2885 | observed issue interval floor |
| f16 | 64x256x16 | UTCHMMA | 128 | 4096 | half rate |
| f16 | 64x128x16 | UTCHMMA | 64 | 4096 | half rate |
| tf32 | 128x256x8 | UTCHMMA | 128 | 4096 | about 1.2 PFLOP/s |
| f8f6f4 (e4m3) | 128x256x32 | UTCQMMA | 128 | 16384 | about 4.9 PFLOP/s |
| i8 | 128x256x32 | UTCIMMA | 128 | 16384 | about 4.9 POP/s |
| mxf8f6f4 block scaled | 128x256x32 | UTCQMMA | 128 | 16384 | same as f8 |
| mxf4 block scaled (2X scale) | 128x256x64 | UTCOMMA | 128 | 32768 | about 9.8 PFLOP/s |
| mxf4nvf4 block scaled (4X scale) | 128x256x64 | UTCOMMA.4X | 128 | 32768 | same as mxf4 |

Interpretation for these samples
- For M=128 and N=128 or 256, the observed issue interval for the sampled shapes is N/2 cycles. K per instruction doubles with each narrower format (tf32 8, f16 16, fp8 32, fp4 64) at the same cycle count, so FLOP/clk doubles at each step.
- M=64 uses half of the 128 TMEM lanes: half the FLOP/clk. Compare with M=128 when the shape permits.
- Small N has a floor of about 45.4 cycles per `tcgen05.mma` (N=32 and N=64 for M=128; also seen with A from TMEM and with `cta_group::2`, and for `tcgen05.shift`), so it is a per-instruction minimum interval, not a data bandwidth limit. With A from shared memory N=64 is slightly worse (47.7) because (4096 + 32N) / 128 B/clk = 48 cycles of shared-memory reads. Use N >= 128 so that N/2 cycles exceeds the floor.
- Fixed latency: `tcgen05.commit` plus `mbarrier` completion with no MMA in flight costs about 370 to 383 cycles. After the last MMA of a 32-MMA burst the completion tail is 340 to 530 cycles. Test independent work per commit within the required completion protocol.
- Reference, same card, legacy `mma.sync` (SASS HMMA, executes in the SM sub-partitions, not TMEM): TF32 `m16n8k8` 8 cycles per sub-partition = 1021 FLOP/clk/SM, f16 `m16n8k16` 2042, int8 `m16n8k32` 4088, same as A100.

## 2. Tensor memory access

TMEM has 128 lanes x 512 columns x 4 B = 256 KB per SM. Lane quadrant of a warp is `warp_id % 4`.

| instruction | SASS | measured |
|---|---|---|
| `tcgen05.alloc.cta_group::1` (32, 128 or 512 columns) | UTCATOMSWS.FIND_AND_SET | 344 cycles, independent of size |
| `tcgen05.dealloc` | UTCATOMSWS / UVIRTCOUNT.DEALLOC (not isolated) | 207 cycles |
| `tcgen05.ld.32x32b.x1` plus wait, dependent | LDTM | about 39 cycles (includes a 6 cycle dependent address update) |
| `tcgen05.ld.32x32b.x8` plus wait, dependent | LDTM.x8 | about 40 cycles |
| `tcgen05.ld.32x32b.x32` plus wait, dependent | LDTM.x32 | about 52 cycles |
| `tcgen05.ld.32x32b.x128` plus wait, dependent | LDTM.x128 | about 105 cycles |
| `tcgen05.ld.32x32b` pipelined, 4 warps | LDTM | x1 5.3 cycles per access per warp (96 B/clk), x8 5.9 (696), x32 8.7 (1884), x128 21.5 (3047 B/clk/SM) |
| `tcgen05.ld.16x256b` pipelined, 4 warps | LDTM | x8 20.5 (799 B/clk/SM), x32 69.3 (945) |
| `tcgen05.st.32x32b` pipelined, 4 warps | STTM | x32 19.2 cycles (852 B/clk/SM), x128 67.0 (978) |
| `tcgen05.cp.cta_group::1.128x256b` smem to TMEM | UTCCP | 64 cycles per instruction (64 B/clk/SM) |
| `tcgen05.wait::ld` / `::st` | no SASS (scoreboard) | no standalone instruction seen here. Retain the required ordering and measure stalls at consumers |

Interpretation for these samples
- Check register pressure when testing wider epilogue loads. x128 reaches about 3 KB/clk/SM, x1 only about 100 B/clk/SM.
- `16x256b` reached only about a third of the `32x32b` bandwidth here. Prefer `32x32b` for the accumulator readout unless the layout requires otherwise.
- TMEM store bandwidth is about a third of the load bandwidth.
- A persistent CTA can try amortizing the observed ~550 cycles for allocation and deallocation across multiple tiles where lifetime permits.

## 3. New scalar and conversion instructions

Throughput is the SM-wide issue interval per warp instruction (1024 threads per SM). "+LOP3" rows carry one `lop3` for the result feedback (0.5 cycles, measured alone); the cvt itself is the row value minus 0.5.

| PTX | SASS | cycles per warp instr per SM | latency | note |
|---|---|---|---|---|
| `fma.rn.f32` (reference) | FFMA | 0.26 | 4.3 | 128 lanes per SM per clock, double the A100 (64) |
| `fma.rn.f32x2` | FFMA2 | 0.50 | 4.4 | two FP32 per thread per instruction: same FLOP/clk as FFMA, half the instructions |
| `add.rn.f32x2` | FADD2 | 0.50 | 4.4 | same |
| `mul.rn.f32x2` | FMUL2 | 0.50 | 4.6 | same |
| `cvt.rn.satfinite.e4m3x2.f32` | F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C | 0.50 (0.995 with +LOP3) | n/a | ALU pipe, shares with LOP3 |
| `cvt.rn.satfinite.e5m2x2.f32` | F2FP...E5M2 | 0.50 | n/a | same |
| `cvt.rn.satfinite.e2m1x2.f32` (fp4) | F2FP...E2M1 | 0.50 | n/a | same |
| `cvt.rp.satfinite.ue8m0x2.f32` | F2FP...E8...RP | 0.50 | n/a | same |
| `cvt.rn.f16x2.e2m1x2` | F2FP.F16.E2M1.UNPACK_B | 0.50 | 4.4 | fp4 to f16x2 |
| `cvt.rn.bf16x2.ue8m0x2` | F2FP.BF16.E8.UNPACK_B | 0.50 | 4.3 | |
| `cvt.rs.satfinite.e2m1x4.f32` (stochastic rounding, 4 values) | 2 x F2FP...RS | about 1.0 (1.49 with +LOP3) | n/a | two SASS per PTX |
| `redux.sync.add.u32` (existing, reference) | REDUX.SUM | 2.0 | about 40 | |
| `redux.sync.max.f32` (new for f32) | CREDUX.MAX.F32 | about 0.5 (0.55 with +IMAD) | 18 with the IMAD feedback | much cheaper than integer `redux` |

The packed conversion rates without feedback are estimates inferred from the combined measurement and a LOP3 control. Validate the instruction mix, scale computation and packing in the actual epilogue.

Legacy numbers re-measured on this card ([legacy results](../assets/measurements/sm100/b200-legacy.json)), for comparison with [A100](measured-a100.md):
- IMAD, `mad.lo.s32`, `mul.lo.s32`, `lop3`, `shl`, `prmt`, `min.s32`: 2 cycles per warp instruction per sub-partition (64 lanes/clk/SM), same as A100. `add.s32` about 1 (IADD3 + IMAD split). `mul.hi.s32` 4.
- MUFU (`rcp`, `rsqrt`, `ex2`, `lg2`, `sin`, `tanh`), `popc`, `brev`, `clz`: 8 cycles per sub-partition (16 lanes/clk/SM), unchanged. `div.rn.f32` 17, `div.full.f32` 10, `sqrt.rn.f32` 12.5.
- FP64 `fma.rn.f64`: 64 lanes/clk/SM (2 cycles per sub-partition), 2x the A100 (32). `fma.rn.f16x2` 64 (A100 111), `bf16x2` 64.
- Shared memory: 128 B/clk/SM, latency 23 cycles, n-way bank conflict = n cycles, as on A100.
- Global memory (dependent loads): L1 hit 41 cycles, L2 hit 505, DRAM 875 (A100: 40 / 284 / 533). Streaming read: DRAM about 7.0 TB/s (23.6 B/clk/SM). The 8 MB and 32 MB working sets both gave 29.7 TB/s (99.6 B/clk/SM), so that number is probably an L1-side limit of the test, not the L2 bandwidth; the L2 bandwidth is not established.
- `shfl.sync`: 4 cycles per sub-partition (32 lanes/clk/SM), latency 24.

## 4. Description of the instructions new in sm_100

Historical instruction notes. Qualifier lists were not exhaustively compiled. For AIC eligibility check [target support](../../aic-kernel-optimize/references/architectures/sm100/architecture.md) and the actual lowering. The target column reflects the original notes, not verified minimum versions.

| instruction | what it does | recorded target |
|---|---|---|
| `tcgen05.alloc` / `dealloc` / `relinquish_alloc_permit` | Warp-wide allocation of 32 to 512 TMEM columns (power of 2) and release; the address is written to shared memory. measured | sm_100a/f |
| `tcgen05.mma` (`.kind::f16, tf32, f8f6f4, i8`) | Single-thread issued MMA, A and B from shared memory (A may be TMEM), D in TMEM, `.cta_group::1/2`. measured, including `cta_group::2` (section 6) | sm_100a/f |
| `tcgen05.mma.block_scale` (`.kind::mxf8f6f4, mxf4, mxf4nvf4`) | MMA with per-block scale factors read from TMEM (MX and NVFP4 formats). measured | sm_100a/f |
| `tcgen05.mma.sp`, `.ws` | Structured sparse and weight-stationary variants. measured (section 6) | sm_100a/f |
| `tcgen05.ld` / `st` (`.32x32b`, `.16x64b`, `.16x128b`, `.16x256b`, `.x1` to `.x128`) | Warp-level move between TMEM lanes/columns and registers, asynchronous, completed by `tcgen05.wait`. measured for 32x32b and 16x256b | sm_100a/f |
| `tcgen05.cp` | smem to TMEM copy (`.128x256b`, `.128x128b`, `.4x256b`, `.64x128b`, `.32x128b` with warpx2/x4 variants, optional fp4/fp6 decompression). measured for 128x256b | sm_100a/f |
| `tcgen05.shift` | Shifts TMEM rows by one lane (used for sliding window). measured, 45.4 cycles | sm_100a/f |
| `tcgen05.commit` | Makes an mbarrier track completion of all earlier `tcgen05.mma/cp/shift` of the thread. measured (latency about 370 cycles) | sm_100a/f |
| `tcgen05.fence::before/after_thread_sync`, `tcgen05.wait::ld/st` | Ordering of async tcgen05 operations with ordinary threads. no separate wait instruction seen in this build | sm_100a/f |
| `fma/add/mul.rn.f32x2` | Packed FP32 pairs in a 64-bit register. measured | sm_100 |
| `cvt` to `.e2m1x2` / `.e4m3x2`/ `.e5m2x2` / `.ue8m0x2` and `cvt.rs` stochastic rounding | FP4, FP6, FP8 and scale format conversions. measured | sm_100a (compile-checked with sm_100a only) |
| `redux.sync.{min,max}.{abs}{.NaN}.f32` | Warp reduction for FP32. measured | sm_100a |
| `st.bulk` | Bulk initialisation of shared memory. measured, 64 B/clk/SM | sm_100 |
| `clusterlaunchcontrol.try_cancel` | Work-stealing scheduler that cancels a not yet launched cluster and returns its coordinates (persistent kernels). measured, 448 cycles per cancel | sm_100 |

## 5. TMA (`cp.async.bulk`, `cp.async.bulk.tensor`)

Raw output: [TMA](../assets/measurements/sm100/b200-tma.txt), source [tma_bench.cu](../scripts/sm100/tma_bench.cu). One thread issues, completion is signalled to an mbarrier with `complete_tx`, data goes global to shared memory without passing through registers. SASS: `UBLKCP.S.G` (1D bulk) and `UTMALDG.2D` (tensor tile). Both are uniform-datapath instructions, not FMA / ALU / LSU pipe instructions.

| measurement | result |
|---|---|
| latency, one 1 KB or 4 KB copy, L2 hit (issue + completion seen by an mbarrier wait) | about 616 cycles; 16 KB: 763 cycles |
| latency, one 16 KB 2D tile, DRAM source | about 959 cycles |
| issuing thread time per `cp.async.bulk` (with `expect_tx`) | about 140 cycles |
| issuing thread time per `cp.async.bulk.tensor` 2D tile (swizzle 128B) | about 265 to 300 cycles |
| throughput, 16 KiB copies, depth 8 (2 barrier groups of 4), L2 resident, one SM | 71.3 B/clk/SM |
| same, all 152 SMs, 32 MiB L2-resident working set | 67.4 B/clk/SM (about 20 TB/s total) |
| DRAM source (1 GiB), 16 KiB at depth 8 or 32 KiB at depth 4, 1D or 2D tile | 25.1 to 25.4 B/clk/SM (about 7.5 TB/s at 1.96 GHz) |
| 4 KB copies, DRAM source | 15 B/clk/SM: the issue cost of about 140 cycles per copy limits small copies |
| `cp.async.bulk.tensor` with 128 B swizzle versus `cp.async.bulk` 1D | same bandwidth for 16 KB and 32 KB copies |

Does TMA take CUDA-core issue or pipe time? Test: 31 warps run an FFMA chain at full rate while thread 0 of warp 0 streams 16 KB copies from DRAM.

| case | FFMA cycles per warp instruction per SM |
|---|---|
| FFMA alone | 0.260 |
| FFMA + `cp.async.bulk` stream | 0.260 |
| FFMA + `cp.async.bulk.tensor` stream | 0.260 |

The FFMA rate does not change. The TMA stream itself ran at 20 B/clk/SM during this test versus 25 alone; the producer warp shares a sub-partition scheduler with seven FFMA warps, which probably delays its issue (not isolated).

Interpretation for these samples
- Compare larger copies with more outstanding requests. At depth 8 in this run, the 16 KiB bulk issue time including barrier accounting was about 144 cycles per copy.
- At 16 KiB, groups of four reached 230 to 243 cycles per copy from L2. Change grouping only if completion and buffer reuse are still guaranteed.
- A 128 x 256 f16 `tcgen05.mma` (K=16) consumes 12 KB of A and B per 128 cycles, so 96 B/clk/SM of operand supply and 96 B/clk of its 128 B/clk shared-memory read bandwidth. Derived from the numbers above, not measured on a real GEMM: TMA from L2 delivered 67.4 B/clk/SM, so a single CTA that loads its own A and B tiles cannot keep the MMA at peak. Reuse through a CTA pair (`cta_group::2`) cuts the per-CTA load to 64 B/clk, which sits at the ingest limit of 62 to 71 B/clk/SM seen with and without multicast (section 6), so peak MMA rate is only just supportable.

## 6. Clusters, CTA-pair MMA, multicast and other features

Raw output [cluster](../assets/measurements/sm100/b200-cluster.txt), source [cluster_bench.cu](../scripts/sm100/cluster_bench.cu). Run individual modes per [methodology](methodology.md).

**Co-resident clusters** (`cudaOccupancyMaxActiveClusters`, 128 threads, 152 SMs):

| cluster size | 1 CTA per SM (200 KB smem) | 2 CTAs per SM (100 KB smem) |
|---|---|---|
| 1 | 152 clusters (152 CTAs) | 304 (304 CTAs) |
| 2 | 76 (152) | 152 (304) |
| 4 | 36 (144) | 74 (296) |
| 8 | 15 (120) | 36 (288) |
| 16 (non-portable) | 7 (112) | 14 (224) |

The numbers in brackets are the CTAs that can run at once. Size 2 uses every SM; size 4 loses 8 SMs, size 8 loses 32 (21%), size 16 loses 40, so SMs are grouped (GPCs) in sizes that do not divide evenly. The GPC layout itself was not queried.

**Cluster communication:**

| item | result |
|---|---|
| `barrier.cluster.arrive.release` + `wait.acquire` | cluster 1: 362 cycles, 2: 366, 4: 379, 8: 389, 16: 419 (the barrier itself costs about 360 even for one CTA) |
| `ld.shared::cluster` dependent load, own CTA | 38.3 cycles |
| `ld.shared::cluster` dependent load, neighbour CTA | 229.2 cycles (cluster 2), 213.8 (cluster 8) |
| `ld.shared::cluster.v4` bandwidth, own CTA through the cluster window | 127.3 B/clk/SM |
| same, from the neighbour CTA (both CTAs reading each other) | 16.0 B/clk/SM (cluster 2), 12.9 (cluster 8) |

**`tcgen05.mma` variants** (f16 in, f32 accumulate; FLOP per clock per SM):

| variant | shape | cycles per MMA | FLOP/clk/SM |
|---|---|---|---|
| `cta_group::1` baseline | 128x256x16 | 128 | 8192 |
| `cta_group::2` (CTA pair, M = 2 x 128) | 256x256x16 | 128 | 8192 |
| `cta_group::2` | 256x128x16 | 63.5 | 8262 |
| `cta_group::2` | 256x64x16 | 45.4 | 5769 |
| A operand from TMEM (`[a_tmem]`) | 128x256x16 | 128 | 8192 |
| A from TMEM | 128x128x16 | 64 | 8192 |
| A from TMEM | 128x64x16 | 45.4 | 5769 |
| `.ws` weight stationary | 128x128x16 | 74 | 7085 |
| `.sp` 2:4 sparse | 128x256, K=32 (dense equivalent) | 160 | 13107 (1.6x dense; descriptor and metadata not validated, so treat as a lower bound) |

The pair launches as a cluster of 2, both CTAs allocate TMEM with `cta_group::2`, only CTA rank 0 issues the MMA, and `tcgen05.commit.cta_group::2 ... multicast::cluster` with mask 3 signals both CTAs' mbarriers. Same FLOP/clk per SM as `cta_group::1`; the benefit is operand traffic (each CTA loads its own A and half of B), see TMA multicast below.

**TMA multicast** (`cp.async.bulk ... .multicast::cluster`; each CTA needs 16 KB per tile; every CTA of a cluster fetches 1/C of the tile and multicasts it to all C CTAs; source 1 GiB in DRAM; non-multicast CTAs of a cluster read the same window and hit L2):

| cluster | mode | delivered into each SM | fetched from L2 per SM |
|---|---|---|---|
| 1 | no multicast | 25.0 B/clk (DRAM bound) | 25.0 |
| 2 | no multicast | 45.7 | 45.7 |
| 2 | multicast | 46.0 | 23.0 |
| 4 | no multicast | 57.8 | 57.8 |
| 4 | multicast | 59.0 | 14.8 |
| 8 | no multicast | 62.2 | 62.2 |
| 8 | multicast | 64.0 | 8.0 |

Multicast divides the L2-to-SM traffic by the cluster size but does not raise what one SM can ingest: delivered bandwidth saturates at about 62 to 71 B/clk/SM (the 71 B/clk is the single-SM L2 result in section 5).

**Other:**

| instruction | result |
|---|---|
| `cp.async.bulk` shared to global (16 KB, DRAM destination) | 27.0 B/clk/SM (8.05 TB/s at 1.96 GHz) |
| `cp.reduce.async.bulk ... add.f32` (16 KB, DRAM) | 10.7 B/clk/SM (3.2 TB/s total), 2.5x slower than a plain store |
| `tcgen05.shift.cta_group::1.down` | 45.4 cycles per instruction (the same minimum interval as small-N MMA) |
| `st.bulk` zero fill of shared memory | 256 cycles per 16 KB = 64 B/clk/SM |
| `clusterlaunchcontrol.try_cancel` plus `try_wait` | 448 cycles per cancel; 4712 of 4864 total CTAs were stolen, 152 ran directly |

## 7. Outside the archived standalone probes

TMA tensor-tile store and reduce (the 1D forms were measured), `cta_group::2` with block-scaled or other kinds, `.ws` and `.sp` with other shapes, sparse metadata correctness, DSMEM atomics and `st.async`, multicast of tensor tiles, the GPC layout behind the cluster occupancy numbers, the interaction of MMA with concurrent TMA / TMEM traffic, and tensor-core throughput under the real power cap.

## 8. Historical FP8 GEMM observations (clock64 / graph timings, B200)

This section only retains historical experiment summaries and lacks the original logs corresponding to these numbers. The following overheads are influenced by scheduling, waiting, clocking, and implementation. General instruction estimation prioritizes the table with original records first. Reproduction can start from [FP8 Experiment](../../aic-kernel-optimize/references/examples/fp8-gemm.md).

| item | result |
|---|---|
| `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` | 4.9 cycles per instruction per warp with 1 to 4 warps (one per sub-partition), 8.7 with 8 warps: 6700 to 7500 FLOP/clk/SM, 46% of the tcgen05 fp8 rate (16384); [microbenchmark](../scripts/sm100/mma_sync_throughput.cu) |
| `mma.sync.m16n8k16` f16 / bf16 f32 accumulate | 8.1 cycles with 4 warps: 2000 FLOP/clk/SM |
| `tcgen05.alloc` + `relinquish_alloc_permit` + mbarrier init + thread barrier | 681 cycles (128^3 one CTA kernel prologue) |
| `tcgen05.mma` (4 instructions, N = 32) + `commit` + wait | 295 cycles |
| `tcgen05.ld.32x32b.x32` + convert + 8 global stores | 500 cycles |
| thread barrier + `tcgen05.dealloc` | 272 cycles |
| `mbarrier.try_wait.parity` on a completed barrier | about 250 cycles per execution (32 waits = 5 us at 4096^3 on the MMA thread) |
| `mbarrier.arrive.release.cluster.shared::cluster` (cross-CTA arrive) | about 25% of a block scaled GEMM kernel more than the plain `mbarrier.arrive.shared::cluster` |
| `tcgen05.cp.cta_group::2.32x128b.warpx4` + `tcgen05.commit` per group of 4 k-blocks | a second commit per group costs 8 us at 4096^3 (10%); no separate copy cost was resolved in that experiment |
| empty kernel in a CUDA graph (per launch) | 0.94 us |
| tensor map in a global memory copy patched on the device | 0.6 to 1.0 us per launch (copy, `tensormap.replace`, `fence.proxy.tensormap::generic.release.gpu` = MEMBAR.GPU) |
