// Every binary32: a shorter round-to-nearest-even to BF16 against cuda_bf16.hpp's __float2bfloat16_rn on sm_70.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
__device__ __forceinline__ uint32_t bf16_rn_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    const uint32_t r = (u + 0x7FFFU + ((u >> 16) & 1U)) >> 16;
    return (u & 0x7FFFFFFFU) > 0x7F800000U ? 0x7FFFU : r;
}
__global__ void check(uint32_t high, unsigned long long* bad, uint32_t* first) {
    const uint32_t lowbase = blockIdx.x * blockDim.x + threadIdx.x; // 2^20 threads, 4096 values each
    unsigned long long n = 0;
    for (uint32_t i = 0; i < 4096; ++i) {
        const uint32_t bits = high | (lowbase << 12) | i;
        const float f = __uint_as_float(bits);
        const __nv_bfloat16 lib = __float2bfloat16_rn(f);
        const uint32_t a = *reinterpret_cast<const unsigned short*>(&lib);
        const uint32_t b = bf16_rn_bits(f) & 0xFFFFU;
        // the value read back as the kernels read it
        const uint32_t fa = __float_as_uint(__bfloat162float(lib)), fb = bf16_rn_bits(f) << 16;
        if (a != b || fa != fb) { ++n; atomicMin(first, bits); }
    }
    if (n) atomicAdd(bad, n);
}
int main() {
    unsigned long long* bad; uint32_t* first;
    CK(cudaMalloc(&bad, 8)); CK(cudaMalloc(&first, 4));
    unsigned long long total = 0; uint32_t f0 = 0xFFFFFFFFu;
    CK(cudaMemset(bad, 0, 8)); CK(cudaMemcpy(first, &f0, 4, cudaMemcpyHostToDevice));
    check<<<4096, 256>>>(0u, bad, first); // lowbase covers bits 12..31: all 2^32 with i
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&total, bad, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&f0, first, 4, cudaMemcpyDeviceToHost));
    printf("all 2^32 binary32 values: %llu differ from __float2bfloat16_rn (first %08x)\n", total, f0);
    return 0;
}
