#include <cstdio>
#include <initializer_list>
#include <cstdlib>
#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
  fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(err)); exit(1); } } while (0)
#include <cstdint>
#include <cuda_runtime.h>
template<int KIND> __global__ void k(float* out, long long* cyc, int iters) {
  uint32_t a0=threadIdx.x, a1=a0+1, a2=a0+2, a3=a0+3, b0=a0*3, b1=a0*5;
  float c[8][4]; for (int i=0;i<8;i++) for (int j=0;j<4;j++) c[i][j]=0;
  long long t0=clock64();
  for (int it=0; it<iters; it++) {
#pragma unroll
    for (int i=0;i<8;i++) {
      if (KIND==0) asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
      if (KIND==1) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
      if (KIND==2) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
    }
  }
  long long t1=clock64();
  float s=0; for (int i=0;i<8;i++) for (int j=0;j<4;j++) s+=c[i][j];
  out[blockIdx.x*blockDim.x+threadIdx.x]=s; if (threadIdx.x==0 && blockIdx.x==0) *cyc=t1-t0;
}
int main(){
  float* o; long long* cy; CHECK(cudaMalloc(&o,1<<20)); CHECK(cudaMallocManaged(&cy,8));
  for (int kind=0; kind<3; kind++) for (int warps : {1,4,8}) {
    int iters=512;
    if(kind==0) k<0><<<1,32*warps>>>(o,cy,iters); if(kind==1) k<1><<<1,32*warps>>>(o,cy,iters); if(kind==2) k<2><<<1,32*warps>>>(o,cy,iters);
    CHECK(cudaDeviceSynchronize());
    if(kind==0) k<0><<<1,32*warps>>>(o,cy,iters); if(kind==1) k<1><<<1,32*warps>>>(o,cy,iters); if(kind==2) k<2><<<1,32*warps>>>(o,cy,iters);
    CHECK(cudaDeviceSynchronize());
    double per=(double)*cy/(iters*8);
    const char* nm[]={"e4m3 m16n8k32","f16 m16n8k16","bf16 m16n8k16"}; double flop=(kind==0?16*8*32:16*8*16)*2.0;
    printf("%s warps=%d: %.1f cycles per mma per warp -> %.0f FLOP/clk/SM\n",nm[kind],warps,per,flop*warps/per);
  }
}
