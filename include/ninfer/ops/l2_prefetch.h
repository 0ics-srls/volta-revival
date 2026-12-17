#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <span>

namespace ninfer::ops {

/// A device byte range to bring into L2.
struct L2PrefetchRange {
    const void* data  = nullptr;
    std::size_t bytes = 0;
};

/// The most ranges one l2_prefetch call takes.
inline constexpr std::size_t kL2PrefetchMaxRanges = 16;

/**
 * Op: l2_prefetch
 *
 * Reads every 16-byte-aligned 16-byte word inside the ranges through L2 (ld.global.cg: cached in L2, not in L1) and
 * discards the values, so a later kernel that reads them finds them in L2 while nothing has evicted them. Device
 * memory is read only; nothing is written. Ranges may be empty, unaligned at their ends (the partial words are
 * skipped) or overlap. At most kL2PrefetchMaxRanges ranges. `ctas` CTAs of 256 threads (at least 1).
 * Execution: stream-ordered; graph capturable.
 */
void l2_prefetch(std::span<const L2PrefetchRange> ranges, int ctas, cudaStream_t stream);

/// Loads l2_prefetch's kernel on the current device (an empty launch, synchronized on `stream`). Under CUDA's lazy
/// module loading a kernel's first launch loads its module under a runtime lock and waits for the kernels in flight:
/// a first l2_prefetch launched while a kernel waits for the host (a CPU or peer miss wait) would hold the host thread
/// that answers it until the wait times out. A caller that prefetches beside such waits prepares first.
void l2_prefetch_prepare(cudaStream_t stream);

} // namespace ninfer::ops
