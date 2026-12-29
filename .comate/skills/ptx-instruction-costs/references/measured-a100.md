# Measured instruction costs: NVIDIA A100-SXM4-80GB (compute capability 8.0)

108 SMs, SM clock about 1238 MHz under this load (estimated from cycle counter vs wall time). All cycle numbers are SM clock cycles and do not depend on the clock estimate.

The SASS histogram is from offline assembly. Check the actual device binary when interpreting the results.

## Arithmetic, special-function and conversion instructions

`ops/clk/SM` is thread-level operations per clock per SM (what NVIDIA's throughput table lists). `cyc/warp-instr/SM` is the SM-wide issue interval for one warp instruction when all four sub-partitions are busy; `cyc/warp-instr/sub-partition` is the same for one scheduler (4x larger). `latency` is the dependent-issue latency from a single-warp chain.

| PTX | SASS per PTX op | pipe | ops/clk/SM | cyc/warp-instr/SM | cyc/warp-instr/sub-partition | latency | note |
|---|---|---|---|---|---|---|---|
| `add.f32` | FADD x1 | FMA | 64.0 | 0.500 | 2.00 | 4.2 |  |
| `mul.f32` | FMUL x1 | FMA | 64.0 | 0.500 | 2.00 | 4.2 |  |
| `fma.rn.f32` | FFMA x1 | FMA | 64.0 | 0.500 | 2.00 | 4.2 |  |
| `max.f32` | FMNMX x1 | ALU | 63.6 | 0.503 | 2.01 | n/a |  |
| `fma.rn.f16x2` | HFMA2 x1 | FMA/FP16 (partial overlap with FFMA) | 111.5 | 0.287 | 1.15 | 8.3 |  |
| `fma.rn.bf16x2` | HFMA2 x1 | FMA/FP16 (partial overlap with FFMA) | 64.1 | 0.499 | 2.00 | 4.4 | half the f16x2 rate on GA100 |
| `fma.rn.f64` | DFMA x1 | FP64 | 32.0 | 1.000 | 4.00 | 6.2 |  |
| `add.f64` | DADD x1 | FP64 | 32.0 | 1.000 | 4.00 | 6.2 |  |
| `rcp.approx.ftz.f32 (+fma)` | MUFU x1 + FFMA x1 | XU (verified: shares with POPC) | 16.0 | 2.001 | 8.01 | 23.2 | paired with an FFMA to stop ptxas folding rcp(rcp(x)); MUFU-bound |
| `rsqrt.approx.ftz.f32` | MUFU x1 | XU (verified: shares with POPC) | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `sqrt.approx.ftz.f32` | MUFU x1 | XU (verified: shares with POPC) | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `ex2.approx.ftz.f32` | MUFU x1 | XU (verified: shares with POPC) | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `lg2.approx.ftz.f32` | MUFU x1 | XU (verified: shares with POPC) | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `sin.approx.ftz.f32` | FMUL x1 + MUFU x1 | XU (MUFU.SIN) + FMA (FMUL range reduction) | 16.0 | 2.002 | 8.01 | 23.2 | FMUL range reduction + MUFU.SIN |
| `tanh.approx.f32` | MUFU x1 | XU (verified: shares with POPC) | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `div.rn.f32` | FFMA x5.09 + BRA x1.14 + MUFU x1.02 + BSSY x1.02 + BSYNC x1.02 | FMA (FFMA chain) + XU (MUFU.RCP) + branch | 7.4 | 4.297 | 17.19 | 57.8 | software sequence with a rare slow path; inf/NaN/denormal operands cost far more |
| `div.full.f32` | FMUL x4 + FSETP x2 + FSEL x2 + MUFU x1 | FMA + ALU + XU (MUFU.RCP) | 13.3 | 2.398 | 9.59 | 43.8 |  |
| `sqrt.rn.f32` | BRA x2.04 + FMUL x2.02 + FFMA x2.02 + ISETP x1.02 | FMA + ALU + branch | 9.9 | 3.226 | 12.90 | 51.9 | software sequence (Newton refinement + slow-path branch) |
| `add.s32` | IMAD x0.59 + IADD3 x0.55 | FMA (IMAD.IADD) + ALU (IADD3), split by ptxas | 120.1 | 0.266 | 1.07 | 5.1 | ptxas splits adds between IMAD (FMA pipe) and IADD3 (ALU pipe) |
| `mad.lo.s32` | IMAD x1.03 | FMA (verified: shares with FFMA) | 64.0 | 0.500 | 2.00 | 4.2 |  |
| `mul.lo.s32` | IMAD x1.03 | FMA (verified: shares with FFMA) | 64.0 | 0.500 | 2.00 | 4.2 |  |
| `mul.hi.s32` | IMAD x1.03 | FMA (verified: shares with FFMA) | 32.0 | 1.000 | 4.00 | 8.2 |  |
| `mul24.lo.s32` | IMAD x1.07 + SGXT x1 | FMA (IMAD) + ALU (SGXT) | 62.6 | 0.511 | 2.05 | 10.4 | no native mul24 on sm_80: IMAD + SGXT |
| `shl.b32` | SHF x1 | ALU | 63.6 | 0.503 | 2.01 | 4.2 |  |
| `and.b32` | LOP3 x0.53 | ALU (verified: shares with SHF) | 126.0 | 0.254 | 1.02 | n/a | ptxas fuses two logic ops into one LOP3; SASS rate is half the PTX rate |
| `xor.b32` | LOP3 x0.53 | ALU (verified: shares with SHF) | 126.0 | 0.254 | 1.02 | n/a | ptxas fuses two logic ops into one LOP3; SASS rate is half the PTX rate |
| `lop3.b32` | LOP3 x1.03 | ALU (verified: shares with SHF) | 63.6 | 0.503 | 2.01 | 4.2 |  |
| `min.s32` | IMNMX x1 | ALU | 63.6 | 0.503 | 2.01 | n/a |  |
| `prmt.b32` | PRMT x1 | ALU | 63.6 | 0.503 | 2.01 | 4.2 |  |
| `popc.b32` | POPC x1 | XU | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `clz.b32` | FLO x1 | XU (FLO) + ALU (IADD3) | 16.0 | 2.001 | 8.00 | 23.3 | FLO + IADD3 |
| `brev.b32` | BREV x1 | XU | 16.0 | 2.000 | 8.00 | 17.1 |  |
| `add.s64` | IMAD x1.13 + IADD3 x1.07 | FMA (IMAD) + ALU (IADD3), two instructions | 57.2 | 0.559 | 2.24 | 4.4 | two 32-bit adds with carry |
| `shfl.sync.bfly.b32` | SHFL x1 | LSU/shuffle | 32.0 | 1.000 | 4.00 | 24.0 |  |

## Tensor-core `mma.sync`

One warp instruction multiplies an MxK by a KxN tile. `FLOPs/clk/SM` counts 2 FLOPs per multiply-add. Cycles per MMA are for one warp instruction.

| PTX | tile MxNxK | SASS | MMAs/clk/SM | cyc/mma/SM | cyc/mma/sub-partition | FLOPs/clk/SM | latency |
|---|---|---|---|---|---|---|---|
| `mma.m16n8k8.tf32` | 16x8x8 | HMMA x1 | 0.499 | 2.00 | 8.02 | 1022 | 24.2 |
| `mma.m16n8k4.tf32` | 16x8x4 | HMMA x1 | 0.994 | 1.01 | 4.02 | 1018 | 16.1 |
| `mma.m16n8k16.f16` | 16x8x16 | HMMA x1 | 0.499 | 2.00 | 8.02 | 2043 | 24.2 |
| `mma.m16n8k8.f16` | 16x8x8 | HMMA x1 | 0.994 | 1.01 | 4.02 | 2036 | 16.1 |
| `mma.m16n8k16.bf16` | 16x8x16 | HMMA x1 | 0.499 | 2.00 | 8.02 | 2044 | 24.2 |
| `mma.m16n8k32.s8` | 16x8x32 | IMMA x1 | 0.499 | 2.00 | 8.02 | 4087 | 24.2 |
| `mma.m8n8k4.f64` | 8x8x4 | DMMA x1 | 0.250 | 4.00 | 16.00 | 128 | 18.0 |

## Which instructions share an execution pipe

For comparable isolated times, a combined time near the maximum suggests overlap. A time near the sum suggests serialization. Strongly imbalanced pairs are inconclusive. Timing alone cannot identify a hardware unit.

| A | B | T_AB / max | T_AB / (T_A + T_B) | verdict |
|---|---|---|---|---|
| `fma.rn.f32` | `mad.lo.s32` | 2.00 | 1.00 | shared pipe (serialized) |
| `fma.rn.f32` | `lop3.b32` | 1.08 | 0.54 | separate pipes (overlap) |
| `fma.rn.f32` | `shl.b32` | 1.08 | 0.54 | separate pipes (overlap) |
| `lop3.b32` | `shl.b32` | 2.00 | 1.00 | shared pipe (serialized) |
| `lop3.b32` | `mad.lo.s32` | 1.07 | 0.54 | separate pipes (overlap) |
| `fma.rn.f32` | `rsqrt.approx.ftz.f32` | 1.00 | 0.80 | separate pipes (overlap) |
| `lop3.b32` | `popc.b32` | 1.00 | 0.80 | separate pipes (overlap) |
| `rsqrt.approx.ftz.f32` | `popc.b32` | 2.00 | 1.00 | shared pipe (serialized) |
| `fma.rn.f32` | `fma.rn.f16x2` | 1.43 | 0.85 | partial overlap |
| `fma.rn.f32` | `fma.rn.f64` | 1.01 | 0.67 | separate pipes (overlap) |

## Shared memory (`ld.shared`)

| access | cyc/warp-instr/SM | bytes/clk/SM | note |
|---|---|---|---|
| ld.shared.u32 (dependent, latency) | | | latency 23.1 cycles |
| ld.shared.b32 x1 stride=1 words | 1.00 | 127.6 | |
| ld.shared.b32 x1 stride=2 words | 2.00 | 63.9 | |
| ld.shared.b32 x1 stride=4 words | 4.00 | 32.0 | |
| ld.shared.b32 x1 stride=8 words | 8.00 | 16.0 | |
| ld.shared.b32 x1 stride=16 words | 16.00 | 8.0 | |
| ld.shared.b32 x1 stride=32 words | 32.00 | 4.0 | |
| ld.shared.b32 x2 stride=1 words | 2.01 | 127.6 | |
| ld.shared.b32 x4 stride=1 words | 4.01 | 127.7 | |

## Global memory

Dependent pointer-chase latency (one thread, includes the address `mad.wide`, about 4 cycles):

| level | cycles per load |
|---|---|
| L1 hit (16 KB, ld.global.ca) | 40 |
| L2 hit (16 MB, ld.global.cg) | 284 |
| DRAM (1 GB, ld.global.cg) | 533 |

Streaming read bandwidth (`ld.global.nc.v4`, whole GPU):

| working set | GB/s | bytes/clk/SM |
|---|---|---|
| L1-resident (8 MB total, 77 KB per SM) | 12459 | 93.2 |
| L2-resident (32 MB total) | 4577 | 34.2 |
| DRAM (2 GB) | 1774 | 13.3 |
