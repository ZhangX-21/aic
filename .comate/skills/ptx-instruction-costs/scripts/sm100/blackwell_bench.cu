// Microbenchmarks for instructions new in sm_100 (Blackwell). Build: see build_blackwell.sh.
// Output: one tab separated row per measurement, for comparison with the archived measurements.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

static int g_sms = 0;
static long long* g_out;  // device, 1024 slots

static long long median_cycles(int nblocks) {
  std::vector<long long> h(nblocks);
  CK(cudaMemcpy(h.data(), g_out, nblocks * sizeof(long long), cudaMemcpyDeviceToHost));
  if (std::any_of(h.begin(), h.end(), [](long long value) { return value < 0; })) {
    fprintf(stderr, "TIMEOUT: discarding all samples from this launch\n");
    exit(1);
  }
  std::sort(h.begin(), h.end());
  return h[nblocks / 2];
}

// ---------------------------------------------------------------------------
// ALU-class instructions. x[c] are independent chains; OP decides the instruction.
// ---------------------------------------------------------------------------
enum {
  F32X2_FMA, F32X2_ADD, F32X2_MUL, F32_FMA,
  CVT_E4M3X2, CVT_E5M2X2, CVT_E2M1X2, CVT_UE8M0X2, CVT_F16X2_E2M1X2, CVT_BF16X2_UE8M0X2,
  CVT_RS_E2M1X4, REDUX_MAX_F32, REDUX_ADD_U32,
  LOP_ONLY, CVT_E4M3X2_LOP2
};

template <int OP>
__device__ __forceinline__ void step(uint64_t& x, uint64_t k, float f0, float f1) {
  float fa = __uint_as_float((uint32_t)x);  // feedback input, keeps the result live
  if (OP == F32X2_FMA) asm volatile("fma.rn.f32x2 %0, %0, %1, %1;" : "+l"(x) : "l"(k));
  if (OP == F32X2_ADD) asm volatile("add.rn.f32x2 %0, %0, %1;" : "+l"(x) : "l"(k));
  if (OP == F32X2_MUL) asm volatile("mul.rn.f32x2 %0, %0, %1;" : "+l"(x) : "l"(k));
  if (OP == F32_FMA) {
    float a = __uint_as_float((uint32_t)x);
    asm volatile("fma.rn.f32 %0, %0, %1, %1;" : "+f"(a) : "f"(f0));
    x = __float_as_uint(a);
  }
  if (OP == CVT_E4M3X2) { uint16_t d; asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(fa), "f"(fa)); x = d; }
  if (OP == CVT_E5M2X2) { uint16_t d; asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(d) : "f"(fa), "f"(fa)); x = d; }
  if (OP == CVT_E2M1X2) { uint16_t d; asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(d) : "f"(fa), "f"(fa)); x = d; }
  if (OP == CVT_UE8M0X2) { uint16_t d; asm volatile("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(d) : "f"(fa), "f"(fa)); x = d; }
  if (OP == CVT_F16X2_E2M1X2) { uint32_t d; asm volatile("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(d) : "r"((uint32_t)x)); x = d; }
  if (OP == CVT_BF16X2_UE8M0X2) { uint32_t d; asm volatile("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(d) : "h"((uint16_t)x)); x = d; }
  if (OP == CVT_RS_E2M1X4) {
    uint16_t d;
    asm volatile("cvt.rs.satfinite.e2m1x4.f32 %0, {%1, %2, %1, %2}, %3;" : "=h"(d) : "f"(fa), "f"(fa), "r"((uint32_t)x));
    x = d;
  }
  // pipe check for the cvt rows: feedback costs one LOP3, so measure LOP3 alone and cvt with two LOP3
  if (OP == LOP_ONLY) { uint32_t v = (uint32_t)x; asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(v) : "r"((uint32_t)k), "r"((uint32_t)(k >> 32))); x = v; }
  if (OP == CVT_E4M3X2_LOP2) {
    uint16_t d; uint32_t v;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(fa), "f"(fa));
    v = d;
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(v) : "r"((uint32_t)k), "r"((uint32_t)(k >> 32)));
    asm volatile("lop3.b32 %0, %0, %1, %2, 0x69;" : "+r"(v) : "r"((uint32_t)(k >> 3)), "r"((uint32_t)(k >> 35)));
    x = v;
  }
  if (OP == REDUX_MAX_F32) { float d; asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(d) : "f"(fa)); x = __float_as_uint(d); }
  if (OP == REDUX_ADD_U32) { uint32_t d; asm volatile("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(d) : "r"((uint32_t)x)); x = d; }
}

template <int OP, int CH>
__global__ void alu_k(long long* out, int iters, uint64_t k, float f0, float f1) {
  uint64_t x[CH];
#pragma unroll
  for (int i = 0; i < CH; i++) x[i] = k + i * 0x10001ull;
  __syncthreads();
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int u = 0; u < 8; u++) {
#pragma unroll
      for (int c = 0; c < CH; c++) step<OP>(x[c], k, f0, f1);
    }
  }
  __syncthreads();
  long long t1 = clock64();
  uint64_t s = 0;
#pragma unroll
  for (int c = 0; c < CH; c++) s ^= x[c];
  if (s == 0x9e3779b97f4a7c15ull) out[1000] = s;
  if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
}

// warp instructions per SM per cycle for `threads` threads per block, and latency with one warp, one chain.
template <int OP, int CH>
static void run_alu(const char* name, uint64_t k = 0x3f8000003f800000ull) {
  const int iters = 100, threads = 1024;
  float f0 = 1.5f, f1 = -0.75f;
  alu_k<OP, CH><<<g_sms, threads>>>(g_out, 5, k, f0, f1);  // warm up
  alu_k<OP, CH><<<g_sms, threads>>>(g_out, iters, k, f0, f1);
  CK(cudaDeviceSynchronize());
  double c = (double)median_cycles(g_sms);
  double winstr = (double)(threads / 32) * iters * 8 * CH;
  printf("%s\tthroughput\tcyc_per_warp_instr_SM=%.3f\twarp_instr_per_clk_SM=%.3f\n", name, c / winstr, winstr / c);
}
template <int OP>
static void run_lat(const char* name, uint64_t k = 0x3f8000003f800000ull) {
  const int iters = 200;
  alu_k<OP, 1><<<1, 32>>>(g_out, 5, k, 1.5f, -0.75f);
  alu_k<OP, 1><<<1, 32>>>(g_out, iters, k, 1.5f, -0.75f);
  CK(cudaDeviceSynchronize());
  long long c;
  CK(cudaMemcpy(&c, g_out, 8, cudaMemcpyDeviceToHost));
  printf("%s\tlatency\tcycles=%.2f\n", name, (double)c / (iters * 8));
}

// ---------------------------------------------------------------------------
// tcgen05 (5th generation tensor core, tensor memory). One CTA per SM, cta_group::1.
// ---------------------------------------------------------------------------
#include "tmem_ops.inc"

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// Shared memory matrix descriptor, no swizzle (layout type 0), version bits = 1 (sm_100).
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 46);
}

__device__ __forceinline__ void tmem_alloc(uint32_t* slot, int cols) {  // whole warp
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(slot)), "r"(cols));
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t taddr, int cols) {  // whole warp
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(cols));
}
__device__ __forceinline__ void mbar_init(uint64_t* b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(b))); }
__device__ __forceinline__ void tc_commit(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
// returns false on timeout so a wrong descriptor cannot hang the GPU
__device__ __forceinline__ bool mbar_wait(uint64_t* b, uint32_t parity) {
  uint32_t ok = 0;
  long long t = clock64();
  while (!ok) {
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
    if (clock64() - t > 400000000LL) return false;
  }
  return true;
}

enum { K_F16, K_TF32, K_F8, K_I8 };
template <int KIND>
__device__ __forceinline__ void mma1(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc) {
  if (KIND == K_F16) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
  if (KIND == K_TF32) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
  if (KIND == K_F8) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
  if (KIND == K_I8) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
}

// out[blockIdx.x] = cycles for nmma back-to-back MMAs plus commit and mbarrier completion (thread 0's view); -1 on timeout.
template <int KIND>
__global__ void mma_k(long long* out, int nmma, uint32_t idesc, uint32_t sbo) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint32_t slot;
  __shared__ uint64_t mbar;
  if (threadIdx.x < 32) tmem_alloc(&slot, 512);
  if (threadIdx.x == 0) mbar_init(&mbar);
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t taddr = slot;
  uint64_t da = make_desc(smem_u32(sm), 128, sbo), db = make_desc(smem_u32(sm) + 16384, 128, sbo);
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    for (int i = 0; i < nmma; i++) mma1<KIND>(taddr, da, db, idesc);
    tc_commit(&mbar);
    bool ok = mbar_wait(&mbar, 0);
    long long t1 = clock64();
    out[blockIdx.x] = ok ? t1 - t0 : -1;
  }
  __syncthreads();
  if (threadIdx.x < 32) tmem_dealloc(taddr, 512);
}

// Block scaled MMA (MX / NV formats): scale factors live in TMEM (columns 256 and 288 here), D at column 0.
enum { B_MXF8, B_MXF4, B_NVF4 };
template <int KIND>
__device__ __forceinline__ void mma_bs(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa, uint32_t sfb) {
  if (KIND == B_MXF8) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb));
  if (KIND == B_MXF4) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X [%0], %1, %2, %3, [%4], [%5], p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb));
  if (KIND == B_NVF4) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb));
}
template <int KIND>
__global__ void mma_bs_k(long long* out, int nmma, uint32_t idesc, uint32_t sbo) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint32_t slot;
  __shared__ uint64_t mbar;
  if (threadIdx.x < 32) tmem_alloc(&slot, 512);
  if (threadIdx.x == 0) mbar_init(&mbar);
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t taddr = slot;
  uint64_t da = make_desc(smem_u32(sm), 128, sbo), db = make_desc(smem_u32(sm) + 16384, 128, sbo);
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    for (int i = 0; i < nmma; i++) mma_bs<KIND>(taddr, da, db, idesc, taddr + 256, taddr + 288);
    tc_commit(&mbar);
    bool ok = mbar_wait(&mbar, 0);
    long long t1 = clock64();
    out[blockIdx.x] = ok ? t1 - t0 : -1;
  }
  __syncthreads();
  if (threadIdx.x < 32) tmem_dealloc(taddr, 512);
}

// tcgen05.cp: shared memory -> tensor memory, 128 lanes x 256 bit per instruction.
__global__ void cp_k(long long* out, int ncp, uint32_t sbo) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint32_t slot;
  __shared__ uint64_t mbar;
  if (threadIdx.x < 32) tmem_alloc(&slot, 512);
  if (threadIdx.x == 0) mbar_init(&mbar);
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t taddr = slot;
  uint64_t da = make_desc(smem_u32(sm), 128, sbo);
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    for (int i = 0; i < ncp; i++) asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" :: "r"(taddr), "l"(da));
    tc_commit(&mbar);
    bool ok = mbar_wait(&mbar, 0);
    long long t1 = clock64();
    out[blockIdx.x] = ok ? t1 - t0 : -1;
  }
  __syncthreads();
  if (threadIdx.x < 32) tmem_dealloc(taddr, 512);
}

// tcgen05.ld / st between tensor memory and registers. WARPS warps in distinct lane quadrants.
// U accesses are issued before one wait. out = cycles for iters * U accesses of one warp. ptxas unrolls the loop and has no
// explicit wait instruction (scoreboard), so without DEP the iterations overlap and the result is a throughput.
template <int SHAPE, int X, int U, bool STORE, bool DEP>
__global__ void tmem_rw_k(long long* out, int iters, uint32_t zero) {
  constexpr int NR = SHAPE == 0 ? X : 4 * X;
  __shared__ uint32_t slot;
  uint32_t r[NR];
  for (int i = 0; i < NR; i++) r[i] = threadIdx.x + i;
  if (threadIdx.x < 32) tmem_alloc(&slot, 512);
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t base = slot + (((threadIdx.x / 32) & 3) * 32 << 16);
  __syncthreads();
  long long t0 = clock64();
  uint32_t sink = 0;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (STORE) { if (SHAPE == 0) tst<X>(base, r); }
      else tld<SHAPE, X>(base, r);
    }
    if (STORE) asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    else asm volatile("tcgen05.wait::ld.sync.aligned;" : "+r"(r[0]), "+r"(r[NR - 1]) :: "memory");
    sink ^= r[0] + r[NR - 1] * 3;
    // DEP: the next address depends on the loaded value (runtime zero), so iterations cannot overlap: this measures latency
    if (DEP) base += r[0] & zero;
  }
  __syncthreads();
  long long t1 = clock64();
  if (sink == 0x12345678u) out[1000] = sink;
  if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
  __syncthreads();
  if (threadIdx.x < 32) tmem_dealloc(slot, 512);
}

// Allocation latency: warp 0 does `iters` alloc + dealloc pairs.
__global__ void alloc_k(long long* out, int iters, int cols) {
  __shared__ uint32_t slot;
  long long ta = 0, td = 0;
  for (int i = 0; i < iters; i++) {
    long long t0 = clock64();
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&slot)), "r"(cols) : "memory");
    __syncwarp();
    uint32_t a = slot;
    long long t1 = clock64();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(a), "r"(cols));
    __syncwarp();
    long long t2 = clock64();
    ta += t1 - t0; td += t2 - t1;
  }
  if (threadIdx.x == 0) { out[0] = ta / iters; out[1] = td / iters; }
}

// ---------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------
static const int MMA_SMEM = 200 * 1024;  // forces one CTA per SM (TMEM is 512 columns per SM)

static uint32_t make_idesc(int cfmt, int afmt, int bfmt, int M, int N) {
  return (cfmt << 4) | (afmt << 7) | (bfmt << 10) | ((N >> 3) << 17) | ((M >> 4) << 24);
}

static long long mma_time(void (*k)(long long*, int, uint32_t, uint32_t), int blocks, int n, uint32_t idesc, uint32_t sbo) {
  k<<<blocks, 128, MMA_SMEM>>>(g_out, n, idesc, sbo);
  cudaError_t e = cudaDeviceSynchronize();
  if (e) { printf("ERROR\t%s\n", cudaGetErrorString(e)); exit(1); }
  return median_cycles(blocks);
}

template <int KIND>
static void run_mma(const char* name, int M, int N, int Kk, int kbytes, int cfmt, int afmt, int bfmt, int blocks) {
  auto k = mma_k<KIND>;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_SMEM));
  uint32_t idesc = make_idesc(cfmt, afmt, bfmt, M, N), sbo = 128 * (kbytes / 16);
  mma_time(k, blocks, 4, idesc, sbo);  // warm up
  long long t0 = mma_time(k, blocks, 0, idesc, sbo), t1 = mma_time(k, blocks, 32, idesc, sbo), t2 = mma_time(k, blocks, 256, idesc, sbo);
  if (t1 < 0 || t2 < 0) { printf("%s\tM=%d N=%d K=%d\tTIMEOUT (descriptor or format problem)\n", name, M, N, Kk); return; }
  double cyc = (double)(t2 - t1) / 224.0;
  double flops = 2.0 * M * N * Kk;
  printf("%s\tM=%d N=%d K=%d\tblocks=%d\tcyc_per_mma=%.2f\tflops_per_clk_SM=%.0f\tcommit_wait_only=%lld\tfirst_mma_latency=%.0f\n",
         name, M, N, Kk, blocks, cyc, flops / cyc, t0, (double)t1 - 32 * cyc);
}

// block scaled idesc: b_sf_id bits 4-5, formats 7-12, N>>3 at 17, scale format at 23 (0 = E4M3, 1 = UE8M0), M>>4 at 24
template <int KIND>
static void run_mma_bs(const char* name, int M, int N, int Kk, int kbytes, int afmt, int bfmt, int scale_fmt) {
  auto k = mma_bs_k<KIND>;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_SMEM));
  uint32_t idesc = (afmt << 7) | (bfmt << 10) | ((N >> 3) << 17) | (scale_fmt << 23) | ((M >> 4) << 24), sbo = 128 * (kbytes / 16);
  auto t = [&](int n) {
    k<<<g_sms, 128, MMA_SMEM>>>(g_out, n, idesc, sbo);
    cudaError_t e = cudaDeviceSynchronize();
    if (e) { printf("ERROR\t%s\t%s\n", name, cudaGetErrorString(e)); exit(1); }
    return median_cycles(g_sms);
  };
  t(4);
  long long t1 = t(32), t2 = t(256);
  if (t1 < 0 || t2 < 0) { printf("%s\tM=%d N=%d K=%d\tTIMEOUT\n", name, M, N, Kk); return; }
  double cyc = (double)(t2 - t1) / 224.0;
  printf("%s\tM=%d N=%d K=%d\tcyc_per_mma=%.2f\tflops_per_clk_SM=%.0f\n", name, M, N, Kk, cyc, 2.0 * M * N * Kk / cyc);
}

static void run_cp() {
  auto k = cp_k;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_SMEM));
  auto t = [&](int n) {
    k<<<g_sms, 128, MMA_SMEM>>>(g_out, n, 256);
    cudaError_t e = cudaDeviceSynchronize();
    if (e) { printf("ERROR\ttcgen05.cp\t%s\n", cudaGetErrorString(e)); exit(1); }
    return median_cycles(g_sms);
  };
  t(4);
  long long t1 = t(32), t2 = t(256);
  if (t1 < 0 || t2 < 0) { printf("tcgen05.cp.128x256b\tTIMEOUT\n"); return; }
  double cyc = (double)(t2 - t1) / 224.0;
  printf("tcgen05.cp.cta_group::1.128x256b\tcyc_per_cp=%.2f\tbytes_per_clk_SM=%.1f\n", cyc, 4096.0 / cyc);
}

template <int SHAPE, int X, int U, bool STORE, bool DEP = false>
static void run_rw(const char* name, int warps) {
  const int iters = 200;
  tmem_rw_k<SHAPE, X, U, STORE, DEP><<<1, 32 * warps>>>(g_out, iters, 0);
  tmem_rw_k<SHAPE, X, U, STORE, DEP><<<1, 32 * warps>>>(g_out, iters, 0);
  cudaError_t e = cudaDeviceSynchronize();
  if (e) { printf("ERROR\t%s\t%s\n", name, cudaGetErrorString(e)); exit(1); }
  long long c;
  CK(cudaMemcpy(&c, g_out, 8, cudaMemcpyDeviceToHost));
  int nr = SHAPE == 0 ? X : 4 * X;
  double per = (double)c / (iters * U);
  double bytes_clk = warps * 32.0 * nr * 4 / per;
  printf("%s\t%s\twarps=%d U=%d\tcycles_per_access_per_warp=%.1f\tbytes_per_clk_SM=%.1f\n", name, DEP ? "dependent (latency)" : "pipelined", warps, U, per, bytes_clk);
}

int main() {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  g_sms = p.multiProcessorCount;
  CK(cudaMalloc(&g_out, 1024 * sizeof(long long)));
  printf("# %s sm_%d%d SMs=%d\n", p.name, p.major, p.minor, g_sms);
  fflush(stdout);

  printf("# ---- packed fp32 and conversion (throughput: cycles per warp instruction per SM, 1024 threads)\n");
  run_alu<F32_FMA, 8>("fma.rn.f32");
  run_alu<F32X2_FMA, 8>("fma.rn.f32x2");
  run_alu<F32X2_ADD, 8>("add.rn.f32x2");
  run_alu<F32X2_MUL, 8>("mul.rn.f32x2");
  run_alu<LOP_ONLY, 8>("lop3.b32 (reference)");
  run_alu<CVT_E4M3X2, 8>("cvt.rn.satfinite.e4m3x2.f32 (+1 LOP3 feedback)");
  run_alu<CVT_E5M2X2, 8>("cvt.rn.satfinite.e5m2x2.f32 (+1 LOP3 feedback)");
  run_alu<CVT_E2M1X2, 8>("cvt.rn.satfinite.e2m1x2.f32 (+1 LOP3 feedback)");
  run_alu<CVT_UE8M0X2, 8>("cvt.rp.satfinite.ue8m0x2.f32 (+1 LOP3 feedback)");
  run_alu<CVT_F16X2_E2M1X2, 8>("cvt.rn.f16x2.e2m1x2");
  run_alu<CVT_BF16X2_UE8M0X2, 8>("cvt.rn.bf16x2.ue8m0x2");
  run_alu<CVT_RS_E2M1X4, 8>("cvt.rs.satfinite.e2m1x4.f32 (+1 LOP3 feedback)");
  run_alu<REDUX_ADD_U32, 8>("redux.sync.add.u32");
  run_alu<REDUX_MAX_F32, 8>("redux.sync.max.f32 (+1 IMAD feedback)");
  run_lat<F32_FMA>("fma.rn.f32");
  run_lat<F32X2_FMA>("fma.rn.f32x2");
  run_lat<F32X2_ADD>("add.rn.f32x2");
  run_lat<F32X2_MUL>("mul.rn.f32x2");
  run_lat<CVT_F16X2_E2M1X2>("cvt.rn.f16x2.e2m1x2");
  run_lat<CVT_BF16X2_UE8M0X2>("cvt.rn.bf16x2.ue8m0x2");
  run_lat<REDUX_ADD_U32>("redux.sync.add.u32");
  run_lat<REDUX_MAX_F32>("redux.sync.max.f32");
  fflush(stdout);

  printf("# ---- tcgen05.mma, one CTA per SM, cta_group::1, operands in shared memory, D in TMEM\n");
  for (int blocks : {1, g_sms}) {
    run_mma<K_F16>("tcgen05.mma kind::f16 (f16 in, f32 acc)", 128, 256, 16, 32, 1, 0, 0, blocks);
    fflush(stdout);
  }
  run_mma<K_F16>("tcgen05.mma kind::f16 (bf16 in, f32 acc)", 128, 256, 16, 32, 1, 1, 1, g_sms);
  run_mma<K_F16>("tcgen05.mma kind::f16", 128, 128, 16, 32, 1, 0, 0, g_sms);
  run_mma<K_F16>("tcgen05.mma kind::f16", 128, 64, 16, 32, 1, 0, 0, g_sms);
  run_mma<K_F16>("tcgen05.mma kind::f16", 128, 32, 16, 32, 1, 0, 0, g_sms);
  run_mma<K_F16>("tcgen05.mma kind::f16", 64, 256, 16, 32, 1, 0, 0, g_sms);
  run_mma<K_F16>("tcgen05.mma kind::f16", 64, 128, 16, 32, 1, 0, 0, g_sms);
  run_mma<K_TF32>("tcgen05.mma kind::tf32", 128, 256, 8, 32, 1, 2, 2, g_sms);
  run_mma<K_TF32>("tcgen05.mma kind::tf32", 128, 128, 8, 32, 1, 2, 2, g_sms);
  run_mma<K_F8>("tcgen05.mma kind::f8f6f4 (e4m3)", 128, 256, 32, 32, 1, 0, 0, g_sms);
  run_mma<K_F8>("tcgen05.mma kind::f8f6f4 (e4m3)", 128, 128, 32, 32, 1, 0, 0, g_sms);
  run_mma<K_I8>("tcgen05.mma kind::i8", 128, 256, 32, 32, 2, 1, 1, g_sms);
  fflush(stdout);
  printf("# ---- block scaled MMA (scale factors in TMEM)\n");
  run_mma_bs<B_MXF8>("tcgen05.mma kind::mxf8f6f4.block_scale (e4m3, ue8m0 scale)", 128, 256, 32, 32, 0, 0, 1);
  fflush(stdout);
  run_mma_bs<B_MXF4>("tcgen05.mma kind::mxf4.block_scale.scale_vec::2X (e2m1, ue8m0 scale)", 128, 256, 64, 32, 1, 1, 1);
  fflush(stdout);
  run_mma_bs<B_NVF4>("tcgen05.mma kind::mxf4nvf4.block_scale.scale_vec::4X (e2m1, e4m3 scale)", 128, 256, 64, 32, 1, 1, 0);
  fflush(stdout);
  printf("# ---- tcgen05.cp (smem to tmem)\n");
  run_cp();
  fflush(stdout);

  printf("# ---- tensor memory <-> registers (one SM)\n");
  run_rw<0, 1, 1, false, true>("tcgen05.ld.32x32b.x1 + wait", 1);
  run_rw<0, 8, 1, false, true>("tcgen05.ld.32x32b.x8 + wait", 1);
  run_rw<0, 32, 1, false, true>("tcgen05.ld.32x32b.x32 + wait", 1);
  run_rw<0, 128, 1, false, true>("tcgen05.ld.32x32b.x128 + wait", 1);
  run_rw<0, 1, 4, false>("tcgen05.ld.32x32b.x1", 4);
  run_rw<0, 8, 4, false>("tcgen05.ld.32x32b.x8", 4);
  run_rw<0, 32, 4, false>("tcgen05.ld.32x32b.x32", 4);
  run_rw<0, 128, 4, false>("tcgen05.ld.32x32b.x128", 4);
  run_rw<1, 8, 4, false>("tcgen05.ld.16x256b.x8", 4);
  run_rw<1, 32, 4, false>("tcgen05.ld.16x256b.x32", 4);
  run_rw<0, 1, 1, true>("tcgen05.st.32x32b.x1 + wait", 1);
  run_rw<0, 32, 1, true>("tcgen05.st.32x32b.x32 + wait", 1);
  run_rw<0, 32, 4, true>("tcgen05.st.32x32b.x32", 4);
  run_rw<0, 128, 4, true>("tcgen05.st.32x32b.x128", 4);
  fflush(stdout);

  printf("# ---- tensor memory allocation (one warp)\n");
  for (int cols : {32, 128, 512}) {
    alloc_k<<<1, 32>>>(g_out, 50, cols);
    CK(cudaDeviceSynchronize());
    long long h[2];
    CK(cudaMemcpy(h, g_out, 16, cudaMemcpyDeviceToHost));
    printf("tcgen05.alloc / dealloc\tcols=%d\talloc_cycles=%lld\tdealloc_cycles=%lld\n", cols, h[0], h[1]);
  }
  return 0;
}
