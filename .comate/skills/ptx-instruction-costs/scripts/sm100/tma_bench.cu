// TMA (cp.async.bulk and cp.async.bulk.tensor) microbenchmarks for sm_100. Build: bash build_blackwell.sh
// Questions: bytes/clk/SM, latency, cost of issuing, and whether FFMA issue is disturbed while TMA runs.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_) { printf("CU error %d at line %d\n", (int)r_, __LINE__); exit(1); } } while (0)

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
__device__ __forceinline__ void expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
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
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tile2d_g2s(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(smem_u32(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}

static int g_sms;
static long long* g_out;
static long long median_cycles(int n) {
  std::vector<long long> h(n);
  CK(cudaMemcpy(h.data(), g_out, n * 8, cudaMemcpyDeviceToHost));
  if (std::any_of(h.begin(), h.end(), [](long long value) { return value < 0; })) {
    fprintf(stderr, "TIMEOUT: discarding all samples from this launch\n");
    exit(1);
  }
  std::sort(h.begin(), h.end());
  return h[n / 2];
}

// MODE 0: 1D bulk copy, MODE 1: 2D tiled tensor copy (128 B swizzle, box 128 x rows).
// Thread 0 of warp 0 is the producer with DEPTH copies in flight. Warps 1.. run FFMA chains when ffma != 0.
// out[blockIdx.x] = producer cycles for ncopies, out[256 + blockIdx.x] = FFMA warp time, out[512 + blockIdx.x] = issue-only cycles.
template <int MODE, int DEPTH>
__global__ void tma_k(long long* out, const char* src, size_t src_bytes, uint32_t bytes, int ncopies, int ffma_iters,
                      const __grid_constant__ CUtensorMap map, int rows_total) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint64_t bars[2];
  if (threadIdx.x == 0) { for (int i = 0; i < 2; i++) mbar_init(&bars[i], 1); }
  asm volatile("fence.mbarrier_init.release.cluster;");
  __syncthreads();
  // each SM streams its own slice of the source so L2 and DRAM see distinct addresses
  size_t slice = (src_bytes / gridDim.x) & ~(size_t)127;
  const char* base = src + slice * blockIdx.x;
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    long long tissue = 0;
    uint32_t nslice = (uint32_t)(slice / bytes);
    // two groups of GS copies, one mbarrier per group: one wait per GS copies (a single try_wait costs about 350 cycles)
    constexpr int GS = DEPTH > 1 ? DEPTH / 2 : 1;
    int rounds = ncopies / GS;
    bool completed = true;
    for (int r = 0; r < rounds; r++) {
      int b = DEPTH > 1 ? (r & 1) : 0;
      if (r >= (DEPTH > 1 ? 2 : 1) && !mbar_wait(&bars[b], ((r / (DEPTH > 1 ? 2 : 1)) - 1) & 1)) { completed = false; break; }
      long long a = clock64();
      expect_tx(&bars[b], bytes * GS);
      for (int g = 0; g < GS; g++) {
        int i = r * GS + g, slot = b * GS + g;
        if (MODE == 0) bulk_g2s(sm + (size_t)slot * bytes, base + (size_t)(i % nslice) * bytes, bytes, &bars[b]);
        else tile2d_g2s(sm + (size_t)slot * bytes, &map, 0, (int)((((size_t)blockIdx.x * 64 + (i % 64)) * (bytes / 128)) % (size_t)(rows_total - (int)(bytes / 128))), &bars[b]);
      }
      tissue += clock64() - a;
    }
    constexpr int groups = DEPTH > 1 ? 2 : 1;
    for (int r = max(0, rounds - groups); completed && r < rounds; r++) {
      completed = mbar_wait(&bars[r % groups], (r / groups) & 1);
    }
    out[blockIdx.x] = completed ? clock64() - t0 : -1;
    out[512 + blockIdx.x] = tissue;
  }
  if (threadIdx.x >= 32 && ffma_iters > 0) {
    float x[8];
    for (int c = 0; c < 8; c++) x[c] = threadIdx.x * 0.001f + c;
    long long t0 = clock64();
    for (int it = 0; it < ffma_iters; it++) {
#pragma unroll
      for (int u = 0; u < 8; u++)
#pragma unroll
        for (int c = 0; c < 8; c++) asm volatile("fma.rn.f32 %0, %0, %1, %1;" : "+f"(x[c]) : "f"(1.0001f));
    }
    long long t1 = clock64();
    float s = 0; for (int c = 0; c < 8; c++) s += x[c];
    if (s == 1234.5f) out[900] = 1;
    if (threadIdx.x == 32) out[256 + blockIdx.x] = t1 - t0;
  }
  __syncthreads();
}

static const int ROWS_TOTAL = 1 << 23;  // x 128 B = 1 GiB tensor for the 2D tile copies

static CUtensorMap make_map(const void* base, int rows_per_copy) {
  CUtensorMap m;
  cuuint64_t dims[2] = {128, (cuuint64_t)ROWS_TOTAL}, strides[1] = {128};
  cuuint32_t box[2] = {128, (cuuint32_t)rows_per_copy}, es[2] = {1, 1};
  CU(cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void*)base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}

struct Res { double copy_cyc, ffma_cyc, issue_cyc; };

template <int MODE, int DEPTH>
static Res run(const char* src, size_t src_bytes, uint32_t bytes, int ncopies, int ffma_iters, int blocks) {
  auto k = tma_k<MODE, DEPTH>;
  int smem = DEPTH * bytes;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  CUtensorMap map = make_map(src, bytes / 128);
  int threads = ffma_iters > 0 ? 1024 : 32;
  CK(cudaMemset(g_out, 0, 1024 * 8));
  k<<<blocks, threads, smem>>>(g_out, src, src_bytes, bytes, ncopies, ffma_iters, map, ROWS_TOTAL);
  cudaError_t e = cudaDeviceSynchronize();
  if (e) { printf("ERROR\t%s\n", cudaGetErrorString(e)); exit(1); }
  Res r;
  r.copy_cyc = (double)median_cycles(blocks);
  std::vector<long long> h(1024);
  CK(cudaMemcpy(h.data(), g_out, 1024 * 8, cudaMemcpyDeviceToHost));
  std::vector<long long> f(h.begin() + 256, h.begin() + 256 + blocks), is(h.begin() + 512, h.begin() + 512 + blocks);
  std::sort(f.begin(), f.end()); std::sort(is.begin(), is.end());
  r.ffma_cyc = (double)f[blocks / 2];
  r.issue_cyc = (double)is[blocks / 2];
  return r;
}

template <int MODE, int DEPTH>
static void report(const char* label, const char* src, size_t src_bytes, uint32_t bytes, int ncopies, int blocks) {
  run<MODE, DEPTH>(src, src_bytes, bytes, ncopies, 0, blocks);  // warm up caches and TLB
  Res r = run<MODE, DEPTH>(src, src_bytes, bytes, ncopies, 0, blocks);
  if (r.copy_cyc < 0) { printf("%s\tTIMEOUT\n", label); return; }
  printf("%s\tbytes=%u depth=%d blocks=%d\tcycles_per_copy=%.1f\tbytes_per_clk_SM=%.1f\tissue_cycles_per_copy=%.1f\n",
         label, bytes, DEPTH, blocks, r.copy_cyc / ncopies, (double)bytes * ncopies / r.copy_cyc, r.issue_cyc / ncopies);
}

int main() {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  g_sms = p.multiProcessorCount;
  CK(cudaMalloc(&g_out, 1024 * 8));
  CK(cudaFree(0));
  size_t dram_bytes = (size_t)1 << 30, l2_bytes = (size_t)32 << 20;  // 1 GiB (also backs the tensor map), 32 MiB
  char* buf;
  CK(cudaMalloc(&buf, dram_bytes));
  CK(cudaMemset(buf, 1, dram_bytes));
  printf("# %s SMs=%d\n# ---- cp.async.bulk (1D) latency, one copy in flight, L2-resident source\n", p.name, g_sms);
  report<0, 1>("cp.async.bulk 1D", buf, 1 << 20, 1024, 64, 1);
  report<0, 1>("cp.async.bulk 1D", buf, 1 << 20, 4096, 64, 1);
  report<0, 1>("cp.async.bulk 1D", buf, 1 << 20, 16384, 64, 1);
  printf("# ---- throughput, copies in flight per CTA, one CTA per SM\n");
  report<0, 8>("cp.async.bulk 1D, 1 SM, L2-resident", buf, 1 << 20, 16384, 500, 1);
  report<0, 8>("cp.async.bulk 1D, all SMs, L2-resident (32 MiB total)", buf, l2_bytes, 16384, 500, g_sms);
  report<0, 8>("cp.async.bulk 1D, all SMs, DRAM (1 GiB total)", buf, dram_bytes, 16384, 500, g_sms);
  report<0, 4>("cp.async.bulk 1D, all SMs, DRAM (1 GiB total)", buf, dram_bytes, 32768, 300, g_sms);
  report<0, 8>("cp.async.bulk 1D, all SMs, DRAM (1 GiB total)", buf, dram_bytes, 4096, 1000, g_sms);
  report<1, 8>("cp.async.bulk.tensor 2D tile (swizzle 128B), all SMs, DRAM", buf, dram_bytes, 16384, 500, g_sms);
  report<1, 4>("cp.async.bulk.tensor 2D tile (swizzle 128B), all SMs, DRAM", buf, dram_bytes, 32768, 300, g_sms);
  report<1, 1>("cp.async.bulk.tensor 2D tile, one copy in flight (latency)", buf, dram_bytes, 16384, 64, 1);
  fflush(stdout);

  printf("# ---- does TMA disturb the FFMA pipe? 31 warps run FFMA, thread 0 streams DRAM -> smem with TMA\n");
  const int fi = 1500;
  Res a = run<0, 8>(buf, dram_bytes, 16384, 0, fi, g_sms);
  Res b = run<0, 8>(buf, dram_bytes, 16384, 4000, fi, g_sms);
  Res c = run<1, 8>(buf, dram_bytes, 16384, 4000, fi, g_sms);
  double winstr = 31.0 * fi * 64;
  printf("FFMA alone\tcycles_per_warp_instr_SM=%.3f\n", a.ffma_cyc / winstr);
  printf("FFMA + cp.async.bulk stream\tcycles_per_warp_instr_SM=%.3f\ttma_bytes_per_clk_SM=%.1f\t(tma_cycles=%.0f ffma_cycles=%.0f)\n",
         b.ffma_cyc / winstr, 16384.0 * 4000 / b.copy_cyc, b.copy_cyc, b.ffma_cyc);
  printf("FFMA + cp.async.bulk.tensor stream\tcycles_per_warp_instr_SM=%.3f\ttma_bytes_per_clk_SM=%.1f\t(tma_cycles=%.0f ffma_cycles=%.0f)\n",
         c.ffma_cyc / winstr, 16384.0 * 4000 / c.copy_cyc, c.copy_cyc, c.ffma_cyc);
  return 0;
}
