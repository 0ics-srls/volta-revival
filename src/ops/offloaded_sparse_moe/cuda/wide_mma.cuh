#pragma once

// Adapted from Infernix a3edb450 src/ops/offloaded_sparse_moe/cuda/wide_expert.cu (Apache-2.0).
// Modified for NInfer-3090: the pieces of the exact int8 mma.sync expert GEMMs shared by the wide routes
// (wide_expert.cu: GGML records at [2560, 640]; wide_expert_q8.cu: Q8_0 records at [2048, 512]): the swizzled int8
// tile layout, cp.async wrappers, the accumulator bias that reads an exact int32 sum as binary32, the canonical
// tree's leaf order and stack fold (canonical_ggml.h steps 4-5), and a job's record address.

#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ops/common/memory.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::offloaded_moe::wide {

inline constexpr int kLeaves = 32; // partials of the canonical row sum
// The accumulator's bias: int32 0x4B400000 + S read as binary32 is 1.5 * 2^23 + S for |S| < 2^22.
inline constexpr int kBias        = 0x4B400000;
inline constexpr float kBiasValue = 12582912.0F;

// Byte offset of 16-byte half h of row r in a [rows][32] int8 tile; rows 4..7 of every 8 swap their
// halves, so the eight rows an ldmatrix phase reads fall in distinct banks.
__device__ __forceinline__ int tile_offset(int r, int h) { return r * 32 + ((h ^ ((r >> 2) & 1)) << 4); }

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    cp_async_zfill_mem<16>(dst, src, valid ? 16 : 0);
}

#if !defined(NINFER_SM70) // the sm_70 paths stage their scales with plain loads
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool valid) {
    cp_async_zfill_mem<4, Cache::ca>(dst, src, valid ? 4 : 0);
}
#endif

__device__ __forceinline__ void cp_commit() { cp_commit_mem(); }
__device__ __forceinline__ void cp_wait_all() { cp_wait_mem<0>(); }

// The leaf at position n of the canonical tree's depth-first order: bitreverse5(n).
__device__ __forceinline__ int leaf_of(int n) { return static_cast<int>(__brev(static_cast<unsigned>(n)) >> 27); }

// Folds leaf n's value into the stack of the canonical tree (stack[q] holds the sum of the last
// complete subtree of 2^q leaves); the root lands in `root` after leaf 31. Every addition is one of
// the butterfly's, on the same operands (binary32 addition commutes exactly).
__device__ __forceinline__ void fold_leaf(int n, float v, float (&stack)[5], float& root) {
    if ((n & 1) == 0) {
        stack[0] = v;
        return;
    }
    v = __fadd_rn(stack[0], v);
    if ((n & 2) == 0) {
        stack[1] = v;
        return;
    }
    v = __fadd_rn(stack[1], v);
    if ((n & 4) == 0) {
        stack[2] = v;
        return;
    }
    v = __fadd_rn(stack[2], v);
    if ((n & 8) == 0) {
        stack[3] = v;
        return;
    }
    v = __fadd_rn(stack[3], v);
    if ((n & 16) == 0) {
        stack[4] = v;
        return;
    }
    root = __fadd_rn(stack[4], v);
}

// fold_leaf for every output of a thread at once: leaf n's trailing ones (uniform across the CTA)
// select one branch-free block, so the folds of all outputs schedule together.
template <int kOutputs>
__device__ __forceinline__ void fold_all(int n, const float (&v)[kOutputs], float (&stack)[kOutputs][5],
                                         float (&root)[kOutputs]) {
    switch (__ffs(~n) - 1) {
    case 0:
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) { stack[o][0] = v[o]; }
        break;
    case 1:
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) { stack[o][1] = __fadd_rn(stack[o][0], v[o]); }
        break;
    case 2:
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) { stack[o][2] = __fadd_rn(stack[o][1], __fadd_rn(stack[o][0], v[o])); }
        break;
    case 3:
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) {
            stack[o][3] = __fadd_rn(stack[o][2], __fadd_rn(stack[o][1], __fadd_rn(stack[o][0], v[o])));
        }
        break;
    case 4:
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) {
            stack[o][4] =
                __fadd_rn(stack[o][3], __fadd_rn(stack[o][2], __fadd_rn(stack[o][1], __fadd_rn(stack[o][0], v[o]))));
        }
        break;
    default:
#pragma unroll
        for (int o = 0; o < kOutputs; ++o) {
            root[o] = __fadd_rn(stack[o][4], __fadd_rn(stack[o][3], __fadd_rn(stack[o][2],
                                                                                 __fadd_rn(stack[o][1], __fadd_rn(stack[o][0], v[o])))));
        }
        break;
    }
}

// A job's record: resolved by the stage kernel when the call stages its misses, else read where it
// lives (a device frame or the mapped host bank).
__device__ __forceinline__ const std::uint8_t* resolve_record(const MoeExpertSource& source,
                                                              const std::uint8_t* const* job_records, int job, int expert) {
    if (job_records != nullptr) { return job_records[job]; }
    const int frame        = source.frames[expert];
    const std::uint64_t fs = source.frame_stride != 0 ? source.frame_stride : source.record_stride;
    return frame >= 0 ? source.frame_base + static_cast<std::uint64_t>(frame) * fs
                      : source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
}

} // namespace ninfer::ops::offloaded_moe::wide
