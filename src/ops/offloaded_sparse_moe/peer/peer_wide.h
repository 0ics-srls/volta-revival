#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The device memory of the peer library's wide entry (include/ninfer/ops/peer_experts_abi.h,
// ninfer_peer_compute_wide), stated once: the library carves its block from it, and offloaded_moe::PeerMissService
// leaves it out of the expert cache's default budget. One piece of `columns` columns is computed at a time; its
// inputs and its sums are double-buffered so the next piece's upload and the previous piece's download run beside it.

#include "ninfer/ops/offloaded_sparse_moe.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::offloaded_moe::peer_wide {

struct Layout {
    std::size_t x[2]{}, ids[2]{}, weights[2]{}, y[2]{}; // the double-buffered piece
    std::size_t outputs = 0, workspace = 0, dispatch = 0;  // the experts of the piece being computed
    std::size_t zero_shared = 0, zero_gate = 0;            // moe_combine's shared term, zero: the sum alone
    std::size_t frames = 0;                                // the layer's frame table
    std::size_t bytes  = 0;
};

// The block of a peer whose layers have at most `experts` experts, for pieces of `columns` columns and `top_k`
// routed experts a column. Every part starts on a 256-byte boundary.
inline Layout layout(MoeShape shape, std::int32_t experts, std::int32_t top_k, std::int32_t columns) {
    const auto up        = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t h  = static_cast<std::size_t>(shape.hidden), p = static_cast<std::size_t>(columns);
    const std::size_t k  = static_cast<std::size_t>(top_k);
    const std::int32_t entries  = top_k * columns;
    const std::int32_t max_jobs = std::min(experts, entries);
    Layout l;
    std::size_t at  = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t offset = at;
        at += up(bytes);
        return offset;
    };
    for (int b = 0; b < 2; ++b) {
        l.x[b]       = take(h * p * 2);
        l.ids[b]     = take(k * p * 4);
        l.weights[b] = take(k * p * 4);
        l.y[b]       = take(h * p * 2);
    }
    l.outputs     = take(h * k * p * 2);
    l.workspace   = take(moe_experts_narrow_workspace_bytes(shape, max_jobs, entries, columns, false));
    l.dispatch    = take(moe_dispatch_bytes(experts, entries));
    l.zero_shared = take(h * p * 2);
    l.zero_gate   = take(p * 4);
    l.frames      = take(static_cast<std::size_t>(experts) * 4);
    l.bytes       = at;
    return l;
}

} // namespace ninfer::ops::offloaded_moe::peer_wide
