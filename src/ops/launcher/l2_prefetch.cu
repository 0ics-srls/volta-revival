// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).

#include "ninfer/ops/l2_prefetch.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kThreads = 256;

struct Ranges {
    const uint4* first[kL2PrefetchMaxRanges];
    unsigned long long words[kL2PrefetchMaxRanges]; // whole aligned 16-byte words of each range
    unsigned long long total;
    int count;
};

// Written only when the XOR of everything read equals one fixed value, so no load is dead code (ptxas removes loads
// whose values nothing uses, volatile asm or not).
__device__ unsigned l2_prefetch_sink;

// Grid-stride over the ranges' words in order.
__global__ void __launch_bounds__(kThreads) l2_prefetch_kernel(Ranges ranges) {
    const auto stride    = static_cast<unsigned long long>(gridDim.x) * kThreads;
    unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * kThreads + threadIdx.x;
    int r                = 0;
    unsigned long long base = 0; // words before range r
    unsigned acc            = 0;
    for (; i < ranges.total; i += stride) {
        while (i >= base + ranges.words[r]) {
            base += ranges.words[r];
            ++r;
        }
        const uint4 v = __ldcg(ranges.first[r] + (i - base));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x5EEDF00DU) { l2_prefetch_sink = acc; }
}

} // namespace

void l2_prefetch(std::span<const L2PrefetchRange> ranges, int ctas, cudaStream_t stream) {
    if (ranges.size() > kL2PrefetchMaxRanges || ctas < 1) {
        throw std::invalid_argument("l2_prefetch: at most 16 ranges and at least one CTA");
    }
    Ranges r{};
    for (const L2PrefetchRange& range : ranges) {
        const auto begin = reinterpret_cast<std::uintptr_t>(range.data);
        const auto first = (begin + 15U) / 16U * 16U;
        const auto end   = (begin + range.bytes) / 16U * 16U;
        if (range.data == nullptr || end <= first) { continue; }
        r.first[r.count] = reinterpret_cast<const uint4*>(first);
        r.words[r.count] = (end - first) / 16U;
        r.total += r.words[r.count];
        ++r.count;
    }
    if (r.total == 0) { return; }
    l2_prefetch_kernel<<<ctas, kThreads, 0, stream>>>(r);
    CUDA_CHECK(cudaGetLastError());
}

void l2_prefetch_prepare(cudaStream_t stream) {
    l2_prefetch_kernel<<<1, kThreads, 0, stream>>>(Ranges{}); // no words: returns at once
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace ninfer::ops
