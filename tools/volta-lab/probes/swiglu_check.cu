// Bit-compare rs_silu8 (branch-free, eight at a time) with canon::silu_c on every binary32.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "ops/common/canonical_math.h"
using namespace ninfer::ops;
__device__ __forceinline__ void rs_silu8(const float* g, float* out) {
    float x[8], n[8], r[8], p[8], e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = -fabsf(g[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { n[i] = canon::rint_rn(canon::mul_rn(x[i], 1.44269502162933349609375F)); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { r[i] = canon::fma_rn(-n[i], 0.693145751953125F, x[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { r[i] = canon::fma_rn(-n[i], 1.428606765330187045e-06F, r[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(1.0F / 5040.0F, r[i], 1.0F / 720.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F / 120.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F / 24.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F / 6.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 0.5F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { p[i] = canon::fma_rn(p[i], r[i], 1.0F); }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k    = static_cast<int>(n[i]);
        const int k1   = k / 2;
        const int k2   = k - k1;
        const float s1 = canon::f32_from_bits(static_cast<std::uint32_t>(k1 + 127) << 23);
        const float s2 = canon::f32_from_bits(static_cast<std::uint32_t>(k2 + 127) << 23);
        e[i]           = canon::mul_rn(canon::mul_rn(p[i], s1), s2);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { e[i] = x[i] < -103.97208404541015625F ? 0.0F : e[i]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = g[i] >= 0.0F ? g[i] : canon::mul_rn(g[i], e[i]); } // the numerator
#pragma unroll
    for (int i = 0; i < 8; ++i) { e[i] = canon::add_rn(1.0F, e[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = canon::div_rn(x[i], e[i]); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = x[i] != x[i] ? canon::f32_from_bits(canon::kCanonicalNan) : x[i]; }
}


__global__ void k(unsigned long long base, unsigned long long* bad, unsigned* first) {
    const unsigned long long i0 = base + ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    float g[8], o[8];
    for (int j = 0; j < 8; ++j) g[j] = __uint_as_float((unsigned)(i0 + j));
    rs_silu8(g, o);
    for (int j = 0; j < 8; ++j) {
        const unsigned a = __float_as_uint(canon::silu_c(g[j])), b = __float_as_uint(o[j]);
        if (a != b) { atomicAdd(bad, 1ULL); atomicMin(first, (unsigned)(i0 + j)); }
    }
}
int main() {
    unsigned long long* bad; unsigned* first;
    cudaMalloc(&bad, 8); cudaMalloc(&first, 4);
    cudaMemset(bad, 0, 8); cudaMemset(first, 0xFF, 4);
    const unsigned long long step = 1ULL << 26;
    for (unsigned long long base = 0; base < (1ULL << 32); base += step) k<<<(unsigned)(step / 8 / 256), 256>>>(base, bad, first);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned long long hb; unsigned hf;
    cudaMemcpy(&hb, bad, 8, cudaMemcpyDeviceToHost); cudaMemcpy(&hf, first, 4, cudaMemcpyDeviceToHost);
    printf("%s: %llu of 2^32 inputs differ (first 0x%08x)\n", cudaGetErrorString(e), hb, hf);
    return hb != 0;
}
