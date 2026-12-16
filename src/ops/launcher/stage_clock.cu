// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).

#include "ninfer/ops/stage_clock.h"

#include "core/device.h"

namespace ninfer::ops {
namespace {

__global__ void stage_clock_kernel(unsigned long long* slots, int stage, int stages) {
    unsigned long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    const unsigned long long last = slots[2 * stages];
    if (last != 0 && now > last) { slots[stage] += now - last; }
    slots[stages + stage] += 1;
    slots[2 * stages] = now;
}

} // namespace

void stage_clock(std::uint64_t* slots, int stage, int stages, cudaStream_t stream) {
    stage_clock_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<unsigned long long*>(slots), stage, stages);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
