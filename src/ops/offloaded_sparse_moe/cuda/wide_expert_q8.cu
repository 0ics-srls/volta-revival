// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The wide route of Q8_0 records at Qwen4-35B-A3B's [E, 2048, 512] shape (wide_expert_q8.h), on integer tensor
// cores: wide_expert.cu's kernels at this shape and format (wide_mma.cuh holds their shared pieces).
//
// Gate/up: a CTA owns one unit (32 intermediates: 32 gate and 32 up rows of 2,048 values, 64 Q8_0 sub-blocks a row)
// of one wide job; the unit's slice (139,264 bytes) does not fit in shared memory beside the tiles, so its rows are
// decoded from the record where it lives (L2 serves a job's later column tiles). Each 64-column tile walks the 32
// leaves of the canonical tree in its depth-first order: leaf l holds sub-blocks l and l + 32, decoded into int8
// tiles two leaves ahead while the columns' A8 codes arrive through a cp.async ring two leaves ahead; each sub-block
// is one m16n8k32 per tile, its exact sum scaled as fma(c * d, P, partial) (Q8_0's multipliers are 1), and each
// leaf folded into the tree's stack. SwiGLU and the A8 cast of h close the tile (the unit is one 32-value group).
// Down: a CTA owns 64 output rows of one job (512 values, 16 sub-blocks, one a leaf, leaves 16..31 +0), decoded
// once into shared memory, and each 64-column tile's h codes arrive in one piece.

#include "ops/offloaded_sparse_moe/cuda/wide_expert_q8.h"

#include "core/device.h"
#include "ops/common/canonical_ggml.h"
#include "ops/common/mma.cuh"
#include "ops/common/smem_limit.h"
#include "ops/offloaded_sparse_moe/cuda/expert_decode.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/offloaded_sparse_moe/cuda/wide_mma.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::ops::offloaded_moe::wide_q8 {
namespace {

// The A8 cast of x, leaf-major: per token and leaf l one 80-byte block, the codes of sub-blocks l and l + 32
// (32 bytes each), then their two FP32 scales (and 8 bytes of padding).
constexpr int kLeafBytes = 80;
constexpr int kXRowBytes = wide::kLeaves * kLeafBytes;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

#if !defined(NINFER_SM70)

using wide::kTileColumns;

constexpr int kHidden       = kQwen4A3bShape.hidden;       // 2,048
constexpr int kIntermediate = kQwen4A3bShape.intermediate; // 512
constexpr int kThreads      = 256;
constexpr int kRows         = 64; // MMA rows of a unit: four m16 tiles
constexpr int kLeafSubs     = 2;  // sub-blocks of one gate/up leaf (K = 2,048: l and l + 32)
constexpr int kGateUpUnits  = kIntermediate / 32; // 16
constexpr int kDownUnits    = kHidden / kRows;    // 32
constexpr int kDownSubs     = kIntermediate / 32; // 16
constexpr int kXGroups      = kHidden / canon::kA8Values; // 64
constexpr int kWStages      = 3; // decoded weight stages (two leaves ahead)
constexpr int kXStages      = 3; // activation stages (two leaves ahead)
constexpr int kLeafScales   = 64; // byte offset of the scales in a leaf block
constexpr int kGateUpRowBytes = kHidden / 32 * 34;     // 2,176
constexpr int kDownRowBytes   = kIntermediate / 32 * 34; // 544
// An entry's h row ([entries][kIntermediate] FP32 for the narrow route): a wide entry's holds its A8 codes
// (bytes 0..511) and scales (bytes 512..575).
constexpr int kHRowBytes = kIntermediate * 4;
constexpr int kMaxDynamicSmem = kMaxDynamicSharedBytes;

static_assert(kXGroups == 2 * wide::kLeaves, "every gate/up leaf has two sub-blocks");
static_assert(kDownSubs <= wide::kLeaves, "down leaves hold one sub-block or none");

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe wide Q8_0 ") + what + ": " + cudaGetErrorString(error));
    }
}

// The A8 cast of every column of x (one thread per 32-value group), the narrow route's function.
__global__ void quantize_x_kernel(const __nv_bfloat16* __restrict__ x, int columns, std::int8_t* __restrict__ xq) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= columns * kXGroups) { return; }
    const int t = i / kXGroups, g = i % kXGroups;
    std::int8_t* block = xq + static_cast<std::size_t>(t) * kXRowBytes + (g % 32) * kLeafBytes;
    int words[8];
    reinterpret_cast<float*>(block + kLeafScales)[g / 32] =
        ggml::quantize_q8_1_group(x + static_cast<std::size_t>(i) * canon::kA8Values, words);
    auto* dst = reinterpret_cast<int4*>(block + 32 * (g / 32));
    dst[0]    = make_int4(words[0], words[1], words[2], words[3]);
    dst[1]    = make_int4(words[4], words[5], words[6], words[7]);
}

struct alignas(16) Tiles {
    std::uint8_t w[kWStages][kLeafSubs][kRows][32];        // decoded weights per stage and sub-block
    std::uint8_t x[kXStages][kLeafSubs][kTileColumns][32]; // the columns' A8 codes
    float wc[kWStages][kLeafSubs][kRows];                  // sub-block scale c (Q8_0's d)
    float xd[kXStages][kTileColumns][4];                   // the columns' A8 scales (the leaf block's tail)
    const std::int8_t* code[kTileColumns];                 // a column's leaf blocks (null past the tile's columns)
};
// The epilogue's h tile [columns][32 intermediates] reuses the activation stages.
static_assert(sizeof(float) * kTileColumns * 32 <= sizeof(Tiles::x));

// Every group but the newest kXStages - 2 has landed.
__device__ __forceinline__ void cp_wait_ahead() { cp_wait_mem<kXStages - 2>(); }

// The columns' A8 codes and scales of leaf n's two sub-blocks into activation stage `st` (nothing past the last
// leaf; the caller commits a group either way, so the group count stays aligned).
__device__ __forceinline__ void load_columns(Tiles& sm, int st, int n) {
    if (n >= wide::kLeaves) { return; }
    const int leaf  = wide::leaf_of(n);
    constexpr int kParts = 2 * kLeafSubs + 1; // 16-byte parts of a leaf block: codes, then the scales
    for (int i = static_cast<int>(threadIdx.x); i < kParts * kTileColumns; i += kThreads) {
        const int c = i / kParts, part = i % kParts;
        const std::int8_t* in  = sm.code[c];
        const std::int8_t* src = (in != nullptr ? in : sm.code[0]) + leaf * kLeafBytes;
        if (part < 2 * kLeafSubs) {
            wide::cp_async16(&sm.x[st][part / 2][0][0] + wide::tile_offset(c, part % 2), src + 16 * part, in != nullptr);
        } else {
            wide::cp_async16(&sm.xd[st][c][0], src + kLeafScales, in != nullptr);
        }
    }
}

// Leaf n's two sub-blocks of the unit's rows decoded into weight stage `st`, one (row, sub-block) per thread: gate
// row r at gate + r * kGateUpRowBytes (r < 32), up row r - 32 at up + (r - 32) * kGateUpRowBytes.
__device__ __forceinline__ void decode_rows(Tiles& sm, int st, int n, const std::uint8_t* gate, const std::uint8_t* up,
                                            const device::ExpertFormat<QType::GGML_Q8_0>::Table& table) {
    if (n >= wide::kLeaves) { return; }
    const int task = static_cast<int>(threadIdx.x);
    if (task < kRows * kLeafSubs) {
        const int r = task % kRows, k = task / kRows;
        const int s = wide::leaf_of(n) + wide::kLeaves * k;
        const std::uint8_t* row = r < kRows / 2 ? gate + r * kGateUpRowBytes : up + (r - kRows / 2) * kGateUpRowBytes;
        const device::Sub sub = device::ExpertFormat<QType::GGML_Q8_0>::decode(row, s, table);
        auto* out = &sm.w[st][k][0][0];
        *reinterpret_cast<int4*>(out + wide::tile_offset(r, 0)) = make_int4(sub.v[0], sub.v[1], sub.v[2], sub.v[3]);
        *reinterpret_cast<int4*>(out + wide::tile_offset(r, 1)) = make_int4(sub.v[4], sub.v[5], sub.v[6], sub.v[7]);
        sm.wc[st][k][r] = sub.c;
    }
}

// The gate/up unit of a wide job (blockIdx.x: the unit, 32 intermediates) for every column of the job, SwiGLU, then
// the A8 cast of each column's h group into the entry's h row. Warp w owns the gate and up m16 tiles of
// intermediates 16 (w % 2) .. and the columns 16 (w / 2) ..: output (t, nt, i) of a thread is at 4 (2 t + nt) + i.
__global__ void __launch_bounds__(kThreads, 1)
    gate_up_kernel(MoeDispatch dispatch, MoeExpertSource source, std::uint64_t up_offset, int top_k,
                   const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ tiles,
                   const std::int32_t* __restrict__ pass_tiles, int pass, const std::int8_t* __restrict__ xq,
                   float* __restrict__ h_rows) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Tiles& sm            = *reinterpret_cast<Tiles*>(smem_raw);
    const int unit       = static_cast<int>(blockIdx.x);
    const int first_tile = pass_tiles[pass], end_tile = pass_tiles[pass + 1];
    const auto table     = device::ExpertFormat<QType::GGML_Q8_0>::table();
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int gq = lane / 4, tig = lane % 4;
    const int pair = warp % 2, cgroup = 16 * (warp / 2);
    const int row_a[2] = {16 * pair, 32 + 16 * pair}; // the warp's gate and up tiles
    constexpr int kO = 16;

    for (int tile = first_tile + static_cast<int>(blockIdx.y); tile < end_tile; tile += static_cast<int>(gridDim.y)) {
        if (tiles[2 * tile + 1] != 0) { continue; } // a job's first tile stands for the job
        const int job    = tiles[2 * tile];
        const int expert = dispatch.jobs[job];
        const int begin = dispatch.offsets[expert], end = dispatch.offsets[expert + 1];
        const std::uint8_t* record = wide::resolve_record(source, job_records, job, expert);
        const std::size_t slice    = static_cast<std::size_t>(unit) * (kRows / 2) * kGateUpRowBytes;
        const std::uint8_t* gate   = record + slice;
        const std::uint8_t* up     = record + up_offset + slice;
        for (int first = begin; first < end; first += kTileColumns) {
            const int count = min(kTileColumns, end - first);
            __syncthreads(); // the previous tile's epilogue has finished with the activation stages
            if (threadIdx.x < kTileColumns) {
                const int c = static_cast<int>(threadIdx.x);
                const int t = dispatch.entries[first + min(c, count - 1)] / top_k;
                sm.code[c]  = c < count ? xq + static_cast<std::size_t>(t) * kXRowBytes : nullptr;
            }
            __syncthreads();
            // Prologue: leaves 0 .. kXStages - 2 of activations in flight; leaves 0 and 1 decoded.
#pragma unroll
            for (int n = 0; n < kXStages - 1; ++n) {
                load_columns(sm, n, n);
                wide::cp_commit();
            }
            decode_rows(sm, 0, 0, gate, up, table);
            decode_rows(sm, 1, 1, gate, up, table);
            cp_wait_ahead();
            __syncthreads();

            float stack[kO][5];
            float root[kO];
#pragma unroll 1
            for (int n = 0; n < wide::kLeaves; ++n) {
                const int xs = n % kXStages, ws = n % kWStages;
                load_columns(sm, (n + kXStages - 1) % kXStages, n + kXStages - 1);
                wide::cp_commit();
                float v[kO];
#pragma unroll
                for (int o = 0; o < kO; ++o) { v[o] = 0.0F; }
                // A warp whose columns all lie past the tile's columns has nothing to store (the epilogue reads
                // only columns < count): its v stays 0.
                if (cgroup < count) {
#pragma unroll
                    for (int k = 0; k < kLeafSubs; ++k) {
                        const auto* wbase = &sm.w[ws][k][0][0];
                        unsigned a[2][4], b[4];
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const int m = lane / 8;
                            const int r = row_a[t] + lane % 8 + 8 * (m & 1);
                            ldmatrix_x4(a[t][0], a[t][1], a[t][2], a[t][3],
                                        static_cast<unsigned>(__cvta_generic_to_shared(wbase + wide::tile_offset(r, m >> 1))));
                        }
                        {
                            const int m = lane / 8;
                            const int c = cgroup + lane % 8 + 8 * (m >> 1);
                            ldmatrix_x4(b[0], b[1], b[2], b[3],
                                        static_cast<unsigned>(__cvta_generic_to_shared(&sm.x[xs][k][0][0] + wide::tile_offset(c, m & 1))));
                        }
                        float cr[2][2];
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
#pragma unroll
                            for (int rh = 0; rh < 2; ++rh) { cr[t][rh] = sm.wc[ws][k][row_a[t] + gq + 8 * rh]; }
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int c0     = cgroup + 8 * nt + 2 * tig;
                            const float d[2] = {sm.xd[xs][c0][k], sm.xd[xs][c0 + 1][k]};
#pragma unroll
                            for (int t = 0; t < 2; ++t) {
                                int acc[4] = {wide::kBias, wide::kBias, wide::kBias, wide::kBias};
                                mma_s8(acc[0], acc[1], acc[2], acc[3], a[t][0], a[t][1], a[t][2], a[t][3], b[2 * nt],
                                       b[2 * nt + 1]);
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    // canon::accumulate with float(P) exact and m = 1: fma(c * d, P, partial).
                                    const float p = __fsub_rn(__int_as_float(acc[i]), wide::kBiasValue);
                                    float& out    = v[4 * (2 * t + nt) + i];
                                    out           = __fmaf_rn(__fmul_rn(cr[t][i / 2], d[i % 2]), p, out);
                                }
                            }
                        }
                    }
                }
                wide::fold_all(n, v, stack, root);
                // Two leaves ahead, after this leaf's tensor work in program order.
                decode_rows(sm, (n + 2) % kWStages, n + 2, gate, up, table);
                cp_wait_ahead();
                __syncthreads();
            }

            // SwiGLU through the activation stages, then the A8 cast of each column's h group.
            wide::cp_wait_all();
            __syncthreads();
            auto* h = reinterpret_cast<float*>(&sm.x[0][0][0][0]); // [column][32]
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = cgroup + 8 * nt + 2 * tig + i % 2;
                    h[c * 32 + 16 * pair + gq + 8 * (i / 2)] = canon::swiglu_f32(root[4 * nt + i], root[4 * (2 + nt) + i]);
                }
            }
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < count) {
                const int c = static_cast<int>(threadIdx.x);
                alignas(16) std::int8_t q[32];
                const float d = canon::a8_quantize_f32(h + c * 32, q);
                auto* row     = reinterpret_cast<std::uint8_t*>(h_rows) + static_cast<std::size_t>(first + c) * kHRowBytes;
                auto* dst     = reinterpret_cast<int4*>(row + 32 * unit);
                dst[0]        = reinterpret_cast<const int4*>(q)[0];
                dst[1]        = reinterpret_cast<const int4*>(q)[1];
                reinterpret_cast<float*>(row + kIntermediate)[unit] = d;
            }
        }
    }
}

// The down unit of a wide job: 64 output rows of the expert's down projection (blockIdx.x) for every column of the
// job. The unit's 16 sub-blocks are decoded once into shared memory and stay while each 64-column tile's A8 codes of
// h arrive; a tile's leaves then run without a barrier (sub-block l is leaf l's only one, leaves 16..31 +0).
struct alignas(16) DownTiles {
    std::uint8_t w[kDownSubs][kRows][32];        // decoded weights
    std::uint8_t x[kDownSubs][kTileColumns][32]; // the tile's A8 codes of h
    float wc[kDownSubs][kRows];                  // sub-block scale
    float xd[kDownSubs][kTileColumns];           // the tile's A8 scales
};

__global__ void __launch_bounds__(kThreads, 1)
    down_kernel(MoeDispatch dispatch, MoeExpertSource source, std::uint64_t down_offset,
                const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ tiles,
                const std::int32_t* __restrict__ pass_tiles, int pass, const float* __restrict__ h_rows,
                std::uint16_t* __restrict__ outputs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    DownTiles& sm        = *reinterpret_cast<DownTiles*>(smem_raw);
    const auto table     = device::ExpertFormat<QType::GGML_Q8_0>::table();
    const int unit       = static_cast<int>(blockIdx.x);
    const int first_tile = pass_tiles[pass], end_tile = pass_tiles[pass + 1];
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int gq = lane / 4, tig = lane % 4;
    const int pair = warp % 2, cgroup = 16 * (warp / 2);
    const int row_a[2] = {32 * pair, 32 * pair + 16};
    for (int tile = first_tile + static_cast<int>(blockIdx.y); tile < end_tile; tile += static_cast<int>(gridDim.y)) {
        if (tiles[2 * tile + 1] != 0) { continue; } // a job's first tile stands for the job
        const int job    = tiles[2 * tile];
        const int expert = dispatch.jobs[job];
        const int begin  = dispatch.offsets[expert], end = dispatch.offsets[expert + 1];
        const std::uint8_t* rows =
            wide::resolve_record(source, job_records, job, expert) + down_offset + static_cast<std::size_t>(unit) * kRows * kDownRowBytes;
        __syncthreads(); // the previous job has finished with shared memory
        for (int task = static_cast<int>(threadIdx.x); task < kRows * kDownSubs; task += kThreads) {
            const int r = task % kRows, s = task / kRows;
            const device::Sub sub = device::ExpertFormat<QType::GGML_Q8_0>::decode(rows + r * kDownRowBytes, s, table);
            *reinterpret_cast<int4*>(&sm.w[s][0][0] + wide::tile_offset(r, 0)) = make_int4(sub.v[0], sub.v[1], sub.v[2], sub.v[3]);
            *reinterpret_cast<int4*>(&sm.w[s][0][0] + wide::tile_offset(r, 1)) = make_int4(sub.v[4], sub.v[5], sub.v[6], sub.v[7]);
            sm.wc[s][r] = sub.c;
        }
        for (int col0 = begin; col0 < end; col0 += kTileColumns) {
            const int count = min(kTileColumns, end - col0);
            __syncthreads(); // decode done (first tile) / the previous tile's reads done
            for (int i = static_cast<int>(threadIdx.x); i < kDownSubs * kTileColumns * 2; i += kThreads) {
                const int s = i / (2 * kTileColumns), c = (i / 2) % kTileColumns, hh = i % 2;
                const auto* row = reinterpret_cast<const std::uint8_t*>(h_rows) + static_cast<std::size_t>(col0 + min(c, count - 1)) * kHRowBytes;
                wide::cp_async16(&sm.x[s][0][0] + wide::tile_offset(c, hh), row + 32 * s + 16 * hh, c < count);
            }
            for (int i = static_cast<int>(threadIdx.x); i < kDownSubs * kTileColumns; i += kThreads) {
                const int s = i / kTileColumns, c = i % kTileColumns;
                const auto* row = reinterpret_cast<const std::uint8_t*>(h_rows) + static_cast<std::size_t>(col0 + min(c, count - 1)) * kHRowBytes;
                wide::cp_async4(&sm.xd[s][c], reinterpret_cast<const float*>(row + kIntermediate) + s, c < count);
            }
            wide::cp_commit();
            wide::cp_wait_all();
            __syncthreads();
            float stack[16][5];
            float root[16];
#pragma unroll
            for (int n = 0; n < wide::kLeaves; ++n) {
                const int s = wide::leaf_of(n);
                float v[16];
                if (s < kDownSubs && cgroup < count) { // a warp past the tile's columns stores nothing
                    unsigned a[2][4], b[4];
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int m = lane / 8;
                        const int r = row_a[t] + lane % 8 + 8 * (m & 1);
                        ldmatrix_x4(a[t][0], a[t][1], a[t][2], a[t][3],
                                    static_cast<unsigned>(__cvta_generic_to_shared(&sm.w[s][0][0] + wide::tile_offset(r, m >> 1))));
                    }
                    {
                        const int m = lane / 8;
                        const int c = cgroup + lane % 8 + 8 * (m >> 1);
                        ldmatrix_x4(b[0], b[1], b[2], b[3],
                                    static_cast<unsigned>(__cvta_generic_to_shared(&sm.x[s][0][0] + wide::tile_offset(c, m & 1))));
                    }
                    float cr[2][2];
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
#pragma unroll
                        for (int rh = 0; rh < 2; ++rh) { cr[t][rh] = sm.wc[s][row_a[t] + gq + 8 * rh]; }
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int c0     = cgroup + 8 * nt + 2 * tig;
                        const float d[2] = {sm.xd[s][c0], sm.xd[s][c0 + 1]};
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            int acc[4] = {wide::kBias, wide::kBias, wide::kBias, wide::kBias};
                            mma_s8(acc[0], acc[1], acc[2], acc[3], a[t][0], a[t][1], a[t][2], a[t][3], b[2 * nt], b[2 * nt + 1]);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float p        = __fsub_rn(__int_as_float(acc[i]), wide::kBiasValue); // m = 1
                                v[4 * (2 * t + nt) + i] = __fmaf_rn(__fmul_rn(cr[t][i / 2], d[i % 2]), p, 0.0F);
                            }
                        }
                    }
                } else {
#pragma unroll
                    for (int o = 0; o < 16; ++o) { v[o] = 0.0F; }
                }
                wide::fold_all(n, v, stack, root);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = cgroup + 8 * nt + 2 * tig + i % 2;
                    if (c >= count) { continue; }
                    const std::size_t column = static_cast<std::size_t>(dispatch.entries[col0 + c]) * kHidden + kRows * unit;
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        outputs[column + row_a[t] + gq + 8 * (i / 2)] = canon::f32_to_bf16_rn(root[4 * (2 * t + nt) + i]);
                    }
                }
            }
        }
    }
}

template <class Kernel>
void allow_smem(Kernel kernel) {
    cudaError_t e = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kMaxDynamicSmem);
    if (e == cudaSuccess) {
        e = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel), cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared);
    }
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe wide Q8_0 shared memory: ") + cudaGetErrorString(e));
    }
}

#endif // !NINFER_SM70

struct Offsets {
    std::size_t xq, skip, tiles, pass_tiles, end;
};

Offsets offsets(std::int32_t max_jobs, std::int32_t entries, std::int32_t columns) {
    const auto t = static_cast<std::size_t>(columns), j = static_cast<std::size_t>(max_jobs);
    Offsets o{};
    std::size_t p   = 0;
    const auto take = [&p](std::size_t bytes) {
        const std::size_t at = p;
        p += round256(bytes);
        return at;
    };
    o.xq         = take(t * kXRowBytes);
    o.skip       = take(j * sizeof(std::int32_t));
    o.tiles      = take(static_cast<std::size_t>(wide::max_tiles(max_jobs, entries)) * 2 * sizeof(std::int32_t));
    o.pass_tiles = take((j + 2) * sizeof(std::int32_t));
    o.end        = p;
    return o;
}

} // namespace

bool enabled() {
#if defined(NINFER_SM70)
    return false;
#else
    const char* v = std::getenv("NINFER_SM89_WIDE_TC");
    return v != nullptr && std::strcmp(v, "1") == 0;
#endif
}

std::size_t workspace_bytes(std::int32_t max_jobs, std::int32_t entries, std::int32_t columns) {
    return offsets(max_jobs, entries, columns).end;
}

Workspace carve(void* base, std::int32_t max_jobs, std::int32_t entries, std::int32_t columns) {
    const Offsets o = offsets(max_jobs, entries, columns);
    auto* p         = static_cast<std::byte*>(base);
    Workspace w;
    w.xq         = reinterpret_cast<std::int8_t*>(p + o.xq);
    w.skip       = reinterpret_cast<std::int32_t*>(p + o.skip);
    w.tiles      = reinterpret_cast<std::int32_t*>(p + o.tiles);
    w.pass_tiles = reinterpret_cast<std::int32_t*>(p + o.pass_tiles);
    return w;
}

void prepare(const std::uint16_t* x, std::int32_t columns, const MoeDispatch& dispatch, std::int32_t max_jobs,
             std::int32_t pass_jobs, const std::int32_t* cpu_flags, const Workspace& workspace, cudaStream_t stream) {
#if defined(NINFER_SM70)
    (void)x, (void)columns, (void)dispatch, (void)max_jobs, (void)pass_jobs, (void)cpu_flags, (void)workspace, (void)stream;
    throw std::logic_error("offloaded_sparse_moe wide Q8_0: not built for sm_70");
#else
    wide::plan(columns, dispatch, max_jobs, pass_jobs, cpu_flags, workspace.skip, workspace.tiles, workspace.pass_tiles,
               stream);
    const int groups = columns * kXGroups;
    quantize_x_kernel<<<(groups + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), columns,
                                                               workspace.xq);
    check_launch("quantize x");
#endif
}

void run_pass(const MoeDispatch& dispatch, const MoeExpertSource& source, std::uint64_t up_offset,
              std::uint64_t down_offset, std::int32_t top_k, std::int32_t max_jobs, std::int32_t pass_jobs,
              std::int32_t pass, const std::uint8_t* const* job_records, const Workspace& workspace, float* h_rows,
              std::uint16_t* outputs, cudaStream_t stream) {
#if defined(NINFER_SM70)
    (void)dispatch, (void)source, (void)up_offset, (void)down_offset, (void)top_k, (void)max_jobs, (void)pass_jobs,
        (void)pass, (void)job_records, (void)workspace, (void)h_rows, (void)outputs, (void)stream;
    throw std::logic_error("offloaded_sparse_moe wide Q8_0: not built for sm_70");
#else
    configure_cuda_device_once([] {
        allow_smem(gate_up_kernel);
        allow_smem(down_kernel);
        return cudaSuccess;
    });
    // The grids' second dimension strides over the pass's jobs (their first tiles).
    const int jobs = std::min(pass_jobs, max_jobs - pass * pass_jobs);
    gate_up_kernel<<<dim3(kGateUpUnits, std::max(1, std::min(jobs, 32))), kThreads, sizeof(Tiles), stream>>>(
        dispatch, source, up_offset, top_k, job_records, workspace.tiles, workspace.pass_tiles, pass, workspace.xq, h_rows);
    check_launch("gate/up");
    down_kernel<<<dim3(kDownUnits, std::max(1, std::min(jobs, 16))), kThreads, sizeof(DownTiles), stream>>>(
        dispatch, source, down_offset, job_records, workspace.tiles, workspace.pass_tiles, pass, h_rows, outputs);
    check_launch("down");
#endif
}

} // namespace ninfer::ops::offloaded_moe::wide_q8
