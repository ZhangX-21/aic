# Hardware model and PTX to SASS mapping (sm_80, A100)

## Streaming multiprocessor layout

An SM has four sub-partitions. Each one has its own warp scheduler (one warp instruction issued per cycle), register file slice and execution pipes. Pipe widths below are the per-SM rates measured in [measured-a100.md](measured-a100.md) divided by 4, and they agree with NVIDIA's published A100 numbers.

- FMA pipe: 16 lanes per sub-partition (64 per SM). Executes FFMA, FADD, FMUL and IMAD. A 32-lane warp instruction occupies it for 2 cycles.
- ALU pipe: 16 lanes (64 per SM). Executes IADD3, LOP3, SHF, PRMT, IMNMX, FMNMX, ISETP, SEL and similar. Runs concurrently with the FMA pipe.
- FP64 pipe: 8 lanes (32 per SM). DFMA, DADD; 4 cycles per warp instruction.
- XU pipe (special functions): 4 lanes (16 per SM). MUFU (rcp, rsqrt, sqrt, ex2, lg2, sin, cos, tanh), POPC, FLO, BREV; 8 cycles per warp instruction.
- Tensor core: one per sub-partition. HMMA/IMMA/DMMA; an `m16n8k8` TF32 or `m16n8k16` FP16 mma occupies it for 8 cycles.
- Load/store and shared memory: SM-wide, 32 lanes per clock, 128 bytes per clock to shared memory. A warp instruction needs one cycle per 128 bytes, plus one extra cycle for each additional bank-conflict wavefront.
- Issue: one warp instruction per sub-partition per cycle, regardless of the pipe. A pipe that is busy for 2 or 8 cycles leaves the scheduler free to issue other pipes' instructions in the meantime. That is the only "dual issue": different pipes overlap, the same pipe serializes.

Pipe sharing verified by running two instruction streams interleaved (`pipes_bench.py`): FFMA and IMAD serialize (same pipe); LOP3 and SHF serialize (same pipe); FFMA and LOP3/SHF overlap; LOP3 and IMAD overlap; FFMA and MUFU overlap; LOP3 and POPC overlap; MUFU and POPC serialize; FFMA and DFMA overlap; FFMA and HFMA2 overlap only partially (1.43x the longer stream), so HFMA2 shares part of the FMA pipe.

## PTX to SASS (ptxas 12.9, `-O3`, sm_80)

One PTX op can become several SASS instructions, or fewer. Count SASS, not PTX.

- `add.f32`, `mul.f32`, `fma.rn.f32`: FADD, FMUL, FFMA.
- `mad.lo.s32`, `mul.lo.s32`: IMAD. `mul.hi.s32`: IMAD.HI at half rate. `mul24.lo.s32`: IMAD + SGXT (no native 24-bit multiply).
- `add.s32`: IADD3 (ALU) or IMAD.IADD (FMA pipe); ptxas balances the two, giving about 2x the single-pipe rate. `add.s64`: two instructions with carry.
- `shl.b32`, `shr`: SHF. `and/or/xor/not`: LOP3, and ptxas fuses two or three logic ops into one LOP3.
- `min/max` on integers: IMNMX; on floats: FMNMX.
- `popc.b32`: POPC. `clz.b32`: FLO + IADD3. `brev.b32`: BREV. `prmt.b32`: PRMT.
- `rcp.approx`, `rsqrt.approx`, `sqrt.approx`, `ex2.approx`, `lg2.approx`, `tanh.approx`: one MUFU each. `sin.approx`: FMUL (range reduction) + MUFU.SIN.
- `div.rn.f32`: about 13 SASS instructions (one MUFU.RCP, about 5 FFMA, 4 MOV, and BSSY/BRA/BSYNC around a rarely taken slow-path call). `div.full.f32`: 9 (MUFU.RCP, 4 FMUL, 2 FSETP, 2 FSEL). `sqrt.rn.f32`: about 11 (FMUL, FFMA, MOV, ISETP and two branches).
- `fma.rn.f16x2`, `bf16x2`: HFMA2.
- `mma.sync` TF32, FP16, BF16: HMMA; INT8: IMMA; FP64: DMMA.
- `shfl.sync`: SHFL. `ld.shared`: LDS; `st.shared`: STS; global: LDG/STG.
- Adjacent scalar shared loads from consecutive addresses are merged into vector loads: 16 scalar `ld.shared.b32` of a thread's 8 contiguous A values and 8 contiguous B values became 4 LDS.128 per k step in the FMA matmul kernel (confirmed in the SASS: 512 FFMA and 32 LDS.128 for 8 k steps). Fewer instructions, same bytes.
- Loop overhead (`sub`, `setp`, `bra`) is 3 extra instructions per loop trip. Unrolling amortizes it.

Inspect your own kernel: `ptxas -arch=sm_80 -O3 k.ptx -o k.cubin && cuobjdump -sass k.cubin`.

## Official compute capability 8.0 limits (CUDA Programming Guide, Compute Capabilities appendix)

- 32-bit registers per SM: 64 K; per thread block: 64 K; per thread: 255.
- Shared memory per SM: up to 164 KB (unified data cache 192 KB, configurable carve-outs 0, 8, 16, 32, 64, 100, 132, 164 KB); per thread block: up to 163 KB.
- Shared memory banks: 32. Local memory per thread: 512 KB. Constant memory: 64 KB.
- Maximum resident blocks per SM: 32. Threads per block: 1024. Warp size 32.
- FP32 to FP64 throughput ratio: 2:1.
- Tensor core input types: FP64, TF32, BF16, FP16, INT8, INT4.

## Official arithmetic throughput table (CUDA C++ Best Practices Guide 13.x, table 5) versus measurement

Values are results per clock per SM for compute capability 8.0. The web copy of the table flattens merged cells, so only rows with an unambiguous 8.0 value are listed.

- FP32 add/mul/fma: 64 (measured 64.0). FP64 add/mul/fma: 32 (measured 32.0).
- Approximate reciprocal, rsqrt, log2, exp2, sin, cos: 16 (measured 16.0).
- 32-bit integer multiply-add: 64 (measured 64.0). Shift: 64 (63.6). Bitwise logic: 64 per SASS instruction (measured 126 PTX ops because of LOP3 fusion, which is 63 per LOP3).
- Integer min/max: 64 (measured 63.6). Popc and clz: 16 (measured 16.0).
- Warp shuffle: 32 (measured 32.0).

The guide also states that the throughput of `__syncthreads()` is 16 operations per clock for compute capability 8.x.
