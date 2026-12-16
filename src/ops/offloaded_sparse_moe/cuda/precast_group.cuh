#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The A8 cast of one 32-value group of BF16 x, four adjacent lanes a group: the cast the narrow route's precast input
// uses (MoeExpertSource::precast_input, moe_layer.cu's precast_kernel), and the one the peer library's fused input
// writes for its narrow calls, so their codes are the same bits.

#include "ops/linear/ggml/ggml_blocks.cuh"

#include <cstdint>

namespace ninfer::ops::offloaded_moe::device {

// Lanes a group (quantize_q8_1_part: the same steps, the amax combined across the lanes).
inline constexpr int kPrecastLanes = 4;

// `raw`: this lane's 8 BF16 values of the group (part p of the four holds values 8 p .. 8 p + 7). Returns the group's
// scale, and the lane's two code words in `words`. Every lane of the warp must call it.
__device__ __forceinline__ float precast_group(uint4 raw, int (&words)[2]) {
    const std::uint32_t bits[4] = {raw.x, raw.y, raw.z, raw.w};
    float value[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        value[2 * j]     = __uint_as_float(bits[j] << 16);
        value[2 * j + 1] = __uint_as_float(bits[j] & 0xFFFF0000U);
    }
    return ggml::quantize_q8_1_part<kPrecastLanes>(value, words);
}

} // namespace ninfer::ops::offloaded_moe::device
