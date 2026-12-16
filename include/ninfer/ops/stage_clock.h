#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

/**
 * A stage boundary on a stream's own clock, for timing a stream's work where events cannot be read each time (a
 * captured graph replayed every decode round): once the stream's earlier work is done, one thread reads the GPU's
 * global timer t (ns), adds t - slots[2 stages] to slots[stage] and 1 to slots[stages + stage], then sets
 * slots[2 stages] = t. slots: device U64 [2 stages + 1] (the stages' times, their boundary counts, the last time),
 * zeroed before the first boundary (which then only sets the last time). Consecutive boundaries thus split the
 * stream's time between them, idle time included, into the stages that end at them. A capturable kernel launch: a
 * graph replays it with the same slots and stage.
 */
void stage_clock(std::uint64_t* slots, int stage, int stages, cudaStream_t stream);

} // namespace ninfer::ops
