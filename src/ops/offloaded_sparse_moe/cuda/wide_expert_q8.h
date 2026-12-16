#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The wide route of Qwen4-35B-A3B's Q8_0 records ([E, 2048, 512], Swift Q8) on integer tensor cores
// (NINFER_SM89_WIDE_TC=1; sm_80 and later builds): in a prompt call of 64 columns or more (wider than any decode or
// verification round), every routed expert with more than kMaxColumns columns (every expert of a call of
// wide::kAllWideColumns columns or more) is computed by exact int8 m16n8k32 mma.sync on
// the record's own codes and the canonical A8 activations, instead of the narrow route's dp4a kernels. It follows
// the arithmetic of canonical_ggml.h step by step (wide_expert.h's method at this shape): each 32-value sub-block's
// exact integer sum is one MMA, read through the accumulator's bias, scaled as fma(c * d, P, partial) in ascending
// sub-blocks, and folded into the 32-leaf tree in the butterfly's order; SwiGLU in FP32, the canonical A8 cast of h,
// and down the same way. So its outputs are the narrow route's bit for bit, and the route of an expert never shows
// in the results. Off (the default), the narrow route runs as before.

#include "ninfer/ops/offloaded_sparse_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::offloaded_moe::wide_q8 {

// Whether the route is on: NINFER_SM89_WIDE_TC=1, read at each call (a planner and the call it plans read the same
// environment), and built (never in sm_70 builds, which have no integer tensor cores).
[[nodiscard]] bool enabled();

// The route's part of moe_experts_narrow's workspace for a call of `columns` columns (after the narrow route's).
struct Workspace {
    std::int8_t* xq     = nullptr; // [columns][32 leaves][80 bytes]: the A8 cast of x, leaf-major
    std::int32_t* skip  = nullptr; // [max_jobs]: the narrow kernels skip a job when nonzero
    std::int32_t* tiles = nullptr; // [wide::max_tiles][2]: (job, first column) of each tile
    std::int32_t* pass_tiles = nullptr; // [passes + 1]
};
[[nodiscard]] std::size_t workspace_bytes(std::int32_t max_jobs, std::int32_t entries, std::int32_t columns);
[[nodiscard]] Workspace carve(void* base, std::int32_t max_jobs, std::int32_t entries, std::int32_t columns);

// Before the passes: the call's tiles and the narrow kernels' skip flags (wide::plan), and the A8 cast of x.
void prepare(const std::uint16_t* x, std::int32_t columns, const MoeDispatch& dispatch, std::int32_t max_jobs,
             std::int32_t pass_jobs, const std::int32_t* cpu_flags, const Workspace& workspace, cudaStream_t stream);

// The wide jobs of pass `pass`: gate/up with SwiGLU and the A8 cast of h into the entries' h rows (codes at byte
// 32 u of unit u, scales at byte 512 + 4 u, in place of the narrow route's FP32 h), then down into `outputs`.
// job_records: the staged records of the pass, or null (each read where it lives). Record geometry: Q8_0 gate/up
// rows of 2,176 bytes (up at up_offset), Q8_0 down rows of 544 bytes at down_offset.
void run_pass(const MoeDispatch& dispatch, const MoeExpertSource& source, std::uint64_t up_offset,
              std::uint64_t down_offset, std::int32_t top_k, std::int32_t max_jobs, std::int32_t pass_jobs,
              std::int32_t pass, const std::uint8_t* const* job_records, const Workspace& workspace, float* h_rows,
              std::uint16_t* outputs, cudaStream_t stream);

} // namespace ninfer::ops::offloaded_moe::wide_q8
