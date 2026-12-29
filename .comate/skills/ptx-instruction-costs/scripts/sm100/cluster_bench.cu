// Cluster, CTA-pair MMA, multicast, TMA store/reduce and other sm_100 features.
// Usage: cluster_bench <test>   (tests: occ, barrier, dsmem, pair_mma, tmem_a, ws, sp, multicast, tma_store, misc, clc)
// Build: bash build_blackwell.sh
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_) { printf("CU error %d at line %d\n", (int)r_, __LINE__); exit(1); } } while (0)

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

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t cluster_size() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt)); }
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

template <typename K, typename... A>
static cudaError_t launch_cluster(K kern, int grid, int block, int smem, int cluster, A... args) {
  if (smem > 48 * 1024) CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  if (cluster > 8) CK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, args...);
  if (e) return e;
  return cudaDeviceSynchronize();
}

// ------------------------------------------------------------------ cluster barrier
__global__ void barrier_k(long long* out, int iters) {
  cluster_sync();
  long long t0 = clock64();
  for (int i = 0; i < iters; i++) cluster_sync();
  long long t1 = clock64();
  if (threadIdx.x == 0 && cluster_rank() == 0) out[blockIdx.x / cluster_size()] = t1 - t0;
}

// ------------------------------------------------------------------ distributed shared memory
// chase: dependent loads through a ring in the shared memory of CTA `target`; bandwidth: all threads load v4 from `target`.
__global__ void dsmem_k(long long* out, int mode, int iters) {
  extern __shared__ __align__(16) uint32_t sm[];  // 16 KB used
  uint32_t me = cluster_rank();
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) sm[i] = (i * 7 + 33) & 4095;
  cluster_sync();
  uint32_t target = mode == 0 ? me : (me + 1) % cluster_size();
  uint32_t base = mapa(smem_u32(sm), target);
  long long t0 = 0, t1 = 0;
  uint32_t v = 0;
  if (mode <= 1) {  // latency, one thread
    if (threadIdx.x == 0) {
      v = 0;
      t0 = clock64();
      for (int i = 0; i < iters; i++) asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(base + v * 4));
      t1 = clock64();
    }
  } else {  // bandwidth, v4 loads from the remote (mode 2) or own (mode 3) CTA, expressed through the cluster window
    if (mode == 3) base = mapa(smem_u32(sm), me);
    uint4 acc = make_uint4(0, 0, 0, 0);
    __syncthreads();
    t0 = clock64();
    for (int i = 0; i < iters; i++) {
#pragma unroll
      for (int u = 0; u < 8; u++) {
        uint4 x;
        asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(base + (((threadIdx.x + (i * 8 + u) * 37) & 1023) << 4)));
        acc.x ^= x.x; acc.y ^= x.y; acc.z ^= x.z; acc.w ^= x.w;
      }
    }
    __syncthreads();
    t1 = clock64();
    v = acc.x ^ acc.y ^ acc.z ^ acc.w;
  }
  if (v == 0xdeadbeef) out[1000] = v;
  if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
  cluster_sync();
}

static void test_occ() {
  printf("# cluster size vs co-resident clusters (one CTA per SM forced by 200 KB shared memory, and 2 CTAs per SM with 100 KB)\n");
  for (int smem : {200 * 1024, 100 * 1024}) {
    for (int c : {1, 2, 4, 8, 16}) {
      CK(cudaFuncSetAttribute(barrier_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      if (c > 8) CK(cudaFuncSetAttribute(barrier_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(c * 64); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = smem;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = c; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
      cfg.attrs = at; cfg.numAttrs = 1;
      int n = -1;
      cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)barrier_k, &cfg);
      if (e) { printf("cluster=%d smem=%dKB\tERROR %s\n", c, smem / 1024, cudaGetErrorString(e)); cudaGetLastError(); continue; }
      printf("cluster=%d smem=%dKB\tmax_active_clusters=%d\tco_resident_CTAs=%d\n", c, smem / 1024, n, n * c);
    }
  }
}

static void test_barrier() {
  printf("# barrier.cluster arrive.release + wait.acquire round trip\n");
  for (int c : {1, 2, 4, 8, 16}) {
    cudaError_t e = launch_cluster(barrier_k, c * 16, 128, 0, c, g_out, 200);
    if (e) { printf("cluster=%d\tERROR %s\n", c, cudaGetErrorString(e)); cudaGetLastError(); continue; }
    printf("cluster=%d\tcycles_per_barrier=%.1f\n", c, (double)median_cycles(16) / 200);
  }
}

static void test_dsmem() {
  printf("# distributed shared memory (cluster of 2 unless noted)\n");
  const char* names[] = {"ld.shared::cluster latency, own CTA", "ld.shared::cluster latency, neighbour CTA",
                         "ld.shared::cluster.v4 bandwidth, neighbour CTA (1024 threads)", "ld.shared::cluster.v4 bandwidth, own CTA (1024 threads)"};
  for (int c : {2, 8}) {
    for (int mode = 0; mode < 4; mode++) {
      int iters = mode < 2 ? 2000 : 2000;
      cudaError_t e = launch_cluster(dsmem_k, c * 16, mode < 2 ? 32 : 1024, 16384, c, g_out, mode, iters);
      if (e) { printf("%s\tERROR %s\n", names[mode], cudaGetErrorString(e)); cudaGetLastError(); continue; }
      double cyc = (double)median_cycles(c * 16) / iters;
      if (mode < 2) printf("cluster=%d %s\tcycles=%.1f\n", c, names[mode], cyc);
      else printf("cluster=%d %s\tbytes_per_clk_per_SM=%.1f\n", c, names[mode], 131072.0 / cyc);
    }
  }
}

// ------------------------------------------------------------------ tcgen05 variants
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 46);
}
template <int G> __device__ __forceinline__ void tmem_alloc(uint32_t* slot, int cols) {
  if (G == 1) asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(slot)), "r"(cols));
  else asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(slot)), "r"(cols));
  if (G == 1) asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  else asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
}
template <int G> __device__ __forceinline__ void tmem_dealloc(uint32_t t, int cols) {
  if (G == 1) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(t), "r"(cols));
  else asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(t), "r"(cols));
}

// VARIANT 0: cta_group::2 (CTA pair, M = 2 x 128), 1: A from TMEM, 2: weight stationary (.ws), 3: sparse (.sp), 4: cta_group::1 baseline
template <int VARIANT>
__device__ __forceinline__ void mma_v(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t aux) {
  if (VARIANT == 0) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
  if (VARIANT == 1) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], [%4], %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(aux));
  if (VARIANT == 2) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.ws.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
  if (VARIANT == 3) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.sp.cta_group::1.kind::f16 [%0], %1, %2, [%4], %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(aux));
  if (VARIANT == 4) asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" :: "r"(d), "l"(a), "l"(b), "r"(idesc));
}

template <int VARIANT>
__global__ void mma_var_k(long long* out, int nmma, uint32_t idesc, uint32_t sbo) {
  extern __shared__ __align__(1024) uint8_t smb[];
  __shared__ uint32_t slot;
  __shared__ uint64_t mbar;
  constexpr int G = VARIANT == 0 ? 2 : 1;
  if (threadIdx.x < 32) tmem_alloc<G>(&slot, 512);
  if (threadIdx.x == 0) mbar_init(&mbar, 1);
  asm volatile("tcgen05.fence::before_thread_sync;");
  if (G == 2) cluster_sync();
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t taddr = slot;
  uint64_t da = make_desc(smem_u32(smb), 128, sbo), db = make_desc(smem_u32(smb) + 16384, 128, sbo);
  bool leader = G == 1 || cluster_rank() == 0;
  if (threadIdx.x == 0 && leader) {
    long long t0 = clock64();
    for (int i = 0; i < nmma; i++) mma_v<VARIANT>(taddr, da, db, idesc, taddr + 256 + (VARIANT == 3 ? 128 : 0));
    if (G == 1) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(smem_u32(&mbar)) : "memory");
    else asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" :: "r"(smem_u32(&mbar)), "h"((uint16_t)3) : "memory");
    bool ok = mbar_wait(&mbar, 0);
    long long t1 = clock64();
    out[G == 2 ? blockIdx.x / 2 : blockIdx.x] = ok ? t1 - t0 : -1;
  }
  bool peer_timeout = G == 2 && threadIdx.x == 0 && !leader && !mbar_wait(&mbar, 0);
  if (G == 2) cluster_sync();
  if (peer_timeout) out[blockIdx.x / 2] = -1;
  __syncthreads();
  if (threadIdx.x < 32) tmem_dealloc<G>(taddr, 512);
}

template <int VARIANT>
static void run_var(const char* name, int M, int N, int Kk, int kbytes, int sparse = 0) {
  auto k = mma_var_k<VARIANT>;
  int cl = VARIANT == 0 ? 2 : 1, grid = (g_sms / cl) * cl, nclusters = grid / cl;
  uint32_t idesc = (1 << 4) | ((N >> 3) << 17) | ((M >> 4) << 24) | (sparse << 2), sbo = 128 * (kbytes / 16);
  auto t = [&](int n) -> long long {
    cudaError_t e = launch_cluster(k, grid, 128, 200 * 1024, cl, g_out, n, idesc, sbo);
    if (e) { printf("ERROR\t%s\t%s\n", name, cudaGetErrorString(e)); exit(1); }
    return median_cycles(nclusters);
  };
  t(4);
  long long t1 = t(32), t2 = t(256);
  if (t1 < 0 || t2 < 0) { printf("%s\tM=%d N=%d K=%d\tTIMEOUT\n", name, M, N, Kk); return; }
  double cyc = (double)(t2 - t1) / 224.0;
  printf("%s\tM=%d N=%d K=%d\tcyc_per_mma=%.2f\tflops_per_clk_per_SM=%.0f\n", name, M, N, Kk, cyc, 2.0 * M * N * Kk / cyc / cl);
}

// ------------------------------------------------------------------ TMA multicast
__device__ __forceinline__ void bulk_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

// Each CTA needs `bytes` per tile. MC: every CTA fetches bytes/C and multicasts it to all C CTAs of the cluster; else each CTA fetches all.
template <bool MC>
__global__ void mc_k(long long* out, const char* src, size_t src_bytes, uint32_t bytes, int tiles) {
  extern __shared__ __align__(1024) uint8_t smb[];
  __shared__ uint64_t bars[2];
  constexpr int GS = 4;
  uint32_t C = cluster_size(), me = cluster_rank();
  if (threadIdx.x == 0) { mbar_init(&bars[0], 1); mbar_init(&bars[1], 1); }
  asm volatile("fence.mbarrier_init.release.cluster;");
  cluster_sync();
  size_t slice = (src_bytes / gridDim.x * C) & ~(size_t)127;  // per cluster window
  const char* base = src + slice * (blockIdx.x / C);
  uint32_t nwin = (uint32_t)(slice / bytes);
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    int rounds = tiles / GS;
    bool completed = true;
    for (int r = 0; r < rounds; r++) {
      int b = r & 1;
      if (r >= 2 && !mbar_wait(&bars[b], ((r >> 1) - 1) & 1)) { completed = false; break; }
      expect_tx(&bars[b], bytes * GS);
      for (int g = 0; g < GS; g++) {
        uint32_t i = r * GS + g;
        uint32_t dst = smem_u32(smb) + (b * GS + g) * bytes;
        const char* s = base + (size_t)(i % nwin) * bytes;
        if (MC) bulk_mc(dst + me * (bytes / C), s + me * (bytes / C), bytes / C, smem_u32(&bars[b]), (uint16_t)((1u << C) - 1));
        else bulk_g2s(dst, s, bytes, smem_u32(&bars[b]));
      }
    }
    constexpr int groups = 2;
    for (int r = max(0, rounds - groups); completed && r < rounds; r++) {
      completed = mbar_wait(&bars[r % groups], (r / groups) & 1);
    }
    out[blockIdx.x] = completed ? clock64() - t0 : -1;
  }
  cluster_sync();
}

// ------------------------------------------------------------------ TMA store and reduce (shared -> global)
template <int MODE>  // 0 store, 1 reduce.add.f32
__global__ void tma_store_k(long long* out, char* dst, size_t dst_bytes, uint32_t bytes, int ncopies) {
  extern __shared__ __align__(1024) uint8_t smb[];
  size_t slice = (dst_bytes / gridDim.x) & ~(size_t)127;
  char* base = dst + slice * blockIdx.x;
  uint32_t nwin = (uint32_t)(slice / bytes);
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    for (int i = 0; i < ncopies; i++) {
      char* d = base + (size_t)(i % nwin) * bytes;
      uint32_t s = smem_u32(smb) + (i & 7) * bytes;
      if (MODE == 0) asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(d), "r"(s), "r"(bytes) : "memory");
      else asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(d), "r"(s), "r"(bytes) : "memory");
      if ((i & 3) == 3) {
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
      }
    }
    asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;" ::: "memory");
    out[blockIdx.x] = clock64() - t0;
  }
}

static void test_multicast(const char* buf, size_t bytes_total) {
  printf("# TMA multicast: every CTA needs 16 KB per tile; DRAM source (1 GiB); delivered bytes per SM and fetched (L2 to SM) bytes per SM\n");
  const int tiles = 400;
  for (int c : {1, 2, 4, 8}) {
    for (int mc = 0; mc < 2; mc++) {
      if (c == 1 && mc) continue;
      auto k = mc ? mc_k<true> : mc_k<false>;
      int grid = (g_sms / c) * c;
      auto run = [&]() { return launch_cluster(k, grid, 32, 8 * 16384, c, g_out, buf, bytes_total, (uint32_t)16384, tiles); };
      cudaError_t e = run();
      if (!e) e = run();
      if (e) { printf("cluster=%d mc=%d\tERROR %s\n", c, mc, cudaGetErrorString(e)); cudaGetLastError(); continue; }
      long long cyc = median_cycles(grid);
      if (cyc < 0) { printf("cluster=%d multicast=%d\tTIMEOUT\n", c, mc); continue; }
      double delivered = 16384.0 * tiles / cyc;
      printf("cluster=%d multicast=%d\tdelivered_B_per_clk_SM=%.1f\tfetched_B_per_clk_SM=%.1f\n", c, mc, delivered, mc ? delivered / c : delivered);
    }
  }
}

static void test_tma_store(char* buf, size_t bytes_total) {
  printf("# TMA store and reduce, shared -> global DRAM (1 GiB), 16 KB per instruction, 4 per commit group\n");
  for (int mode = 0; mode < 2; mode++) {
    auto k = mode ? tma_store_k<1> : tma_store_k<0>;
    auto run = [&]() { return launch_cluster(k, g_sms, 32, 8 * 16384, 1, g_out, buf, bytes_total, (uint32_t)16384, 400); };
    cudaError_t e = run();
    if (!e) e = run();
    if (e) { printf("mode=%d\tERROR %s\n", mode, cudaGetErrorString(e)); cudaGetLastError(); continue; }
    double cyc = (double)median_cycles(g_sms);
    printf("%s\tbytes_per_clk_SM=%.1f\ttotal_TB_per_s_at_1.96GHz=%.2f\n", mode ? "cp.reduce.async.bulk.add.f32" : "cp.async.bulk shared->global",
           16384.0 * 400 / cyc, 16384.0 * 400 / cyc * g_sms * 1.96e9 / 1e12);
  }
}

// ------------------------------------------------------------------ tcgen05.shift, st.bulk, clusterlaunchcontrol
__device__ __forceinline__ void commit1(uint64_t* b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
__global__ void shift_k(long long* out, int n, int what) {
  extern __shared__ __align__(1024) uint8_t smb[];
  __shared__ uint32_t slot;
  __shared__ uint64_t mbar;
  if (threadIdx.x < 32) tmem_alloc<1>(&slot, 512);
  if (threadIdx.x == 0) mbar_init(&mbar, 1);
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t taddr = slot;
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    if (what == 0) {  // tcgen05.shift: move TMEM rows down by one lane
      for (int i = 0; i < n; i++) asm volatile("tcgen05.shift.cta_group::1.down [%0];" :: "r"(taddr) : "memory");
      commit1(&mbar);
      bool ok = mbar_wait(&mbar, 0);
      out[blockIdx.x] = ok ? clock64() - t0 : -1;
    } else {  // st.bulk: zero 16 KB of shared memory per instruction
      for (int i = 0; i < n; i++) asm volatile("st.bulk.weak.shared::cta [%0], %1, 0;" :: "r"(smem_u32(smb) + (i & 7) * 16384), "r"(16384) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      out[blockIdx.x] = clock64() - t0;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32) tmem_dealloc<1>(taddr, 512);
}

// Persistent CTAs steal not yet launched CTAs of the grid. Each stolen CTA counts as work.
__global__ void clc_k(long long* out, int* counter, long long* lat) {
  extern __shared__ __align__(1024) uint8_t smb[];
  __shared__ __align__(16) uint64_t resp[2];
  __shared__ uint64_t mbar;
  if (threadIdx.x == 0) mbar_init(&mbar, 1);
  asm volatile("fence.mbarrier_init.release.cluster;");
  __syncthreads();
  if (threadIdx.x == 0) {
    int stolen = 0, n = 0;
    long long total = 0;
    uint32_t ph = 0;
    while (true) {
      long long t0 = clock64();
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16;" :: "r"(smem_u32(&mbar)) : "memory");
      asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];"
                   :: "r"(smem_u32(resp)), "r"(smem_u32(&mbar)) : "memory");
      if (!mbar_wait(&mbar, ph)) { lat[blockIdx.x] = -1; return; }
      ph ^= 1;
      total += clock64() - t0;
      n++;
      uint32_t ok;
      asm volatile("{ .reg .b128 r; .reg .pred p; ld.shared.b128 r, [%1]; clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r; selp.u32 %0, 1, 0, p; }"
                   : "=r"(ok) : "r"(smem_u32(resp)) : "memory");
      if (!ok) break;
      stolen++;
    }
    atomicAdd(counter, stolen);
    if (n) lat[blockIdx.x] = total / n;
  }
}

static void test_misc() {
  printf("# tcgen05.shift and st.bulk\n");
  for (int what = 0; what < 2; what++) {
    auto t = [&](int n) {
      cudaError_t e = launch_cluster(shift_k, g_sms, 128, 200 * 1024, 1, g_out, n, what);
      if (e) { printf("ERROR %s\n", cudaGetErrorString(e)); exit(1); }
      return median_cycles(g_sms);
    };
    t(4);
    long long t1 = t(32), t2 = t(256);
    double cyc = (double)(t2 - t1) / 224.0;
    if (what == 0) printf("tcgen05.shift.cta_group::1.down\tcycles_per_instruction=%.2f\t(t32=%lld t256=%lld)\n", cyc, t1, t2);
    else printf("st.bulk (16 KB zero fill)\tcycles_per_instruction=%.2f\tbytes_per_clk_SM=%.1f\n", cyc, 16384.0 / cyc);
  }
}

static void test_clc() {
  printf("# clusterlaunchcontrol.try_cancel: %d CTAs, 200 KiB shared memory per CTA\n", g_sms * 32);
  int* counter; long long* lat;
  CK(cudaMalloc(&counter, 4)); CK(cudaMemset(counter, 0, 4));
  int grid = g_sms * 32;
  CK(cudaMalloc(&lat, sizeof(*lat) * grid)); CK(cudaMemset(lat, 0, sizeof(*lat) * grid));
  CK(cudaFuncSetAttribute(clc_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024));
  clc_k<<<grid, 32, 200 * 1024>>>(g_out, counter, lat);
  cudaError_t e = cudaDeviceSynchronize();
  if (e) { printf("ERROR %s\n", cudaGetErrorString(e)); exit(1); }
  int c; CK(cudaMemcpy(&c, counter, 4, cudaMemcpyDeviceToHost));
  std::vector<long long> h(grid);
  CK(cudaMemcpy(h.data(), lat, grid * 8, cudaMemcpyDeviceToHost));
  std::vector<long long> v;
  for (long long x : h) {
    if (x < 0) { fprintf(stderr, "TIMEOUT: cluster cancellation\n"); exit(1); }
    if (x > 0) v.push_back(x);
  }
  std::sort(v.begin(), v.end());
  printf("stolen_CTAs=%d of %d\tCTAs_that_measured=%zu\tmedian_cycles_per_try_cancel=%lld\n", c, grid, v.size(), v.empty() ? 0 : v[v.size() / 2]);
}

int main(int argc, char** argv) {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  g_sms = p.multiProcessorCount;
  CK(cudaMalloc(&g_out, 4096 * 8));
  CK(cudaMemset(g_out, 0, 4096 * 8));
  const char* t = argc > 1 ? argv[1] : "all";
  printf("# %s SMs=%d test=%s\n", p.name, g_sms, t);
  bool all = !strcmp(t, "all");
  if (all || !strcmp(t, "occ")) test_occ();
  if (all || !strcmp(t, "barrier")) test_barrier();
  if (all || !strcmp(t, "dsmem")) test_dsmem();
  if (!strcmp(t, "pair_mma")) {  // run each in its own process: a faulting instruction poisons the context
    run_var<4>("tcgen05.mma cta_group::1 (baseline)", 128, 256, 16, 32);
    run_var<0>("tcgen05.mma cta_group::2 (pair)", 256, 256, 16, 32);
    run_var<0>("tcgen05.mma cta_group::2 (pair)", 256, 128, 16, 32);
    run_var<0>("tcgen05.mma cta_group::2 (pair)", 256, 64, 16, 32);
  }
  if (!strcmp(t, "tmem_a")) {
    run_var<1>("tcgen05.mma A from TMEM", 128, 256, 16, 32);
    run_var<1>("tcgen05.mma A from TMEM", 128, 128, 16, 32);
    run_var<1>("tcgen05.mma A from TMEM", 128, 64, 16, 32);
  }
  if (!strcmp(t, "multicast") || !strcmp(t, "tma_store")) {
    char* buf; size_t n = (size_t)1 << 30;
    CK(cudaMalloc(&buf, n)); CK(cudaMemset(buf, 1, n));
    if (!strcmp(t, "multicast")) test_multicast(buf, n); else test_tma_store(buf, n);
  }
  if (!strcmp(t, "misc")) test_misc();
  if (!strcmp(t, "clc")) test_clc();
  if (!strcmp(t, "ws")) run_var<2>("tcgen05.mma.ws", 128, 128, 16, 32);
  if (!strcmp(t, "sp")) run_var<3>("tcgen05.mma.sp (2:4 sparse)", 128, 256, 32, 64, 1);
  return 0;
}
