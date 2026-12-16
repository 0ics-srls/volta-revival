// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// ExpertResidency::lend with partial RAM residency, on the GPU and without a model: small records, one layer without
// a RAM slot to give. Whatever a lend does, every expert keeps a valid copy: the frame the table names, or its RAM
// slot, holds the expert's own bytes.
//
//   fits      the cheapest run of 8 frames holds an expert of the full layer, though a run of 29 frames (what
//             lendable() finds) avoids it: the lend takes a run whose experts all have a slot.
//   returned  the caller overwrites the lent frames and gives them back: the refilled cache is valid.
//   refused   a lend refused for want of a slot changes nothing, and the next one works.

#include "core/vram_budget.h"
#include "models/qwen4_exp/program/expert_residency.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

namespace {

constexpr std::uint32_t kLayers = 4, kExperts = 32, kFrames = 38, kRun = 8;
constexpr std::uint64_t kStride = 4096;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++g_failures; }
}

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error)); }
}

// Expert `key`'s record: its key in every word, with the word's index.
std::vector<std::uint32_t> record(std::uint32_t key) {
    std::vector<std::uint32_t> out(kStride / 4);
    for (std::size_t i = 0; i < out.size(); ++i) { out[i] = (key + 1) << 16 | static_cast<std::uint32_t>(i); }
    return out;
}

// How many experts have no valid copy where the round would read them.
int lost(const ExpertResidency& cache) {
    int bad = 0;
    std::vector<std::uint32_t> bytes(kStride / 4);
    for (std::uint32_t key = 0; key < kLayers * kExperts; ++key) {
        const std::int32_t frame = cache.host_table()[key];
        if (frame >= 0) {
            cuda_ok(cudaMemcpy(bytes.data(), cache.frame_base() + static_cast<std::uint64_t>(frame) * cache.frame_stride(),
                               kStride, cudaMemcpyDeviceToHost),
                    "read of a frame");
        } else {
            const std::uint8_t* slot = cache.cpu_slot_table(key / kExperts)[key % kExperts];
            if (slot == nullptr) {
                ++bad;
                continue;
            }
            std::memcpy(bytes.data(), slot, kStride);
        }
        bad += bytes != record(key) ? 1 : 0;
    }
    return bad;
}

void run() {
    TextConfig config;
    config.num_hidden_layers = kLayers;
    config.moe               = MoeConfig{.experts = kExperts, .top_k = 4};

    // Layer 0 holds two experts in VRAM only and has slots for the other 30: none to give. The others hold 12 each
    // in VRAM only, with 12 free slots.
    ExpertResidency::PartialSetup setup;
    setup.slots      = {kExperts - 2, kExperts, kExperts, kExperts};
    setup.allow_lend = true;
    setup.read       = [](std::uint32_t layer, std::uint32_t first, std::uint32_t count, std::span<std::byte> out) {
        for (std::uint32_t i = 0; i < count; ++i) {
            std::memcpy(out.data() + i * kStride, record(layer * kExperts + first + i).data(), kStride);
        }
    };
    ExpertResidency cache(config, std::vector<const std::uint8_t*>(kLayers, nullptr),
                          std::vector<std::uint64_t>(kLayers, kStride), 8, 0, std::move(setup));
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreate(&stream), "cudaStreamCreate");
    const auto vram = open_vram_budget_source(0);
    check(cache.resize(kFrames, stream, *vram).frames == kFrames, "the cache has its 38 frames");

    // place_partial hands out frames from the top, one expert of each layer in turn: the first eight, layer 0's two
    // among them, end in the last eight frames. They are the coldest, the next eight by far the hottest.
    std::vector<std::uint32_t> keys;
    for (std::uint32_t e = 0; e < 12; ++e) {
        for (std::uint32_t l = e < 2 ? 0 : 1; l < kLayers; ++l) { keys.push_back(l * kExperts + e); }
    }
    ExpertResidency::SavedState state;
    state.counts.assign(kLayers * kExperts, 5);
    for (std::size_t i = 0; i < keys.size(); ++i) { state.counts[keys[i]] = i < 8 ? 0 : i < 16 ? 1000 : 1; }
    check(cache.place_partial(keys, &state, 1U << 20, stream) == kFrames, "38 experts are placed in VRAM");
    check(cache.host_table()[0] >= static_cast<std::int32_t>(kFrames - kRun) &&
              cache.host_table()[1] >= static_cast<std::int32_t>(kFrames - kRun),
          "the full layer's two experts are in the cheapest eight frames");
    check(lost(cache) == 0, "every expert has a valid copy at the start");

    const std::uint32_t can = cache.lendable();
    check(can == kFrames - kFrames / 4, "a run of 29 frames fits (lendable " + std::to_string(can) + ")");
    ExpertResidency::FrameLease lease;
    try {
        lease = cache.lend(kRun, stream);
    } catch (const std::runtime_error& error) { std::printf("   refused: %s\n", error.what()); }
    check(lease.valid() && lease.count == kRun, "eight frames are lent, as lendable() promised");
    cache.drain(stream);
    check(lost(cache) == 0, "every expert has a valid copy while the frames are lent or after the refusal");
    if (lease.valid()) {
        const auto first = static_cast<std::int32_t>(lease.first);
        check(std::none_of(cache.host_table(), cache.host_table() + kLayers * kExperts,
                           [&](std::int32_t f) { return f >= first && f < first + static_cast<std::int32_t>(kRun); }),
              "no expert is read from a lent frame");
        cuda_ok(cudaMemsetAsync(lease.memory.data, 0xEE, lease.memory.bytes, stream), "use of the lent frames");
        cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        (void)cache.give_back(lease, stream);
        cache.drain(stream);
        check(lost(cache) == 0 && cache.lent_frames() == 0, "every expert has a valid copy after the give-back");
    }

    const std::vector<std::int32_t> before(cache.host_table(), cache.host_table() + kLayers * kExperts);
    (void)ExpertResidency::refuse_lends(1);
    bool refused = false;
    try {
        lease = cache.lend(kRun, stream);
    } catch (const std::runtime_error&) { refused = true; }
    check(ExpertResidency::refuse_lends(0) == 0 && refused, "the lend is refused");
    cache.drain(stream);
    check(cache.lent_frames() == 0 && std::equal(before.begin(), before.end(), cache.host_table()),
          "a refused lend leaves every expert in its frame");
    check(lost(cache) == 0, "every expert has a valid copy after a refused lend");
    lease = cache.lend(kRun, stream);
    cache.drain(stream);
    check(lease.valid() && lost(cache) == 0, "the next lend works");
    (void)cache.give_back(lease, stream);
    cache.drain(stream);
    check(lost(cache) == 0, "every expert has a valid copy at the end");
    cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
}

} // namespace

int main() {
    try {
        run();
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::puts(g_failures == 0 ? "ninfer_qwen4_exp_residency_lend_test: ok" : "FAIL: ninfer_qwen4_exp_residency_lend_test");
    return g_failures == 0 ? 0 : 1;
}
