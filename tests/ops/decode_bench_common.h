#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// Shared by the decode benches (test_qsa_decode_bench.cu, test_hc_route_decode_bench.cu): synthetic device buffers at
// a model's shapes, GGML Q8_0 weight views over them, knobs from the environment and a captured CUDA graph.

#include "core/arena.h"
#include "core/weight.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::test::decode_bench {

// An integer knob from the environment, `fallback` when unset; out of [lo, hi] throws.
inline int env_int(const char* name, int fallback, int lo, int hi) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    const int n = std::atoi(value);
    if (n < lo || n > hi) { throw std::invalid_argument(std::string(name) + " out of range"); }
    return n;
}

// Random bytes, made once and copied over every buffer (a bench needs distinct addresses, not distinct values).
inline const std::vector<std::uint8_t>& noise() {
    static const std::vector<std::uint8_t> bytes = [] {
        std::vector<std::uint8_t> out(32ULL << 20);
        std::mt19937 rng(20261217U);
        for (std::size_t i = 0; i < out.size(); i += 4) {
            const std::uint32_t word = rng();
            std::memcpy(out.data() + i, &word, 4);
        }
        return out;
    }();
    return bytes;
}

// `bytes` of a repeating pattern: the noise, or the noise with each `stride`-byte record's first two bytes set to
// `head` (a GGML Q8_0 block's FP16 scale), or every 16-bit word set to `head` when stride is 2.
inline DeviceBuffer filled(std::size_t bytes, std::size_t stride = 0, std::uint16_t head = 0) {
    DeviceBuffer d(bytes);
    const auto& src = noise();
    // A whole number of records a chunk, so the pattern stays in step across chunks.
    std::vector<std::uint8_t> chunk(std::min(bytes, stride == 0 ? src.size() : src.size() / stride * stride));
    std::memcpy(chunk.data(), src.data(), chunk.size());
    if (stride != 0) {
        for (std::size_t i = 0; i + 2 <= chunk.size(); i += stride) { std::memcpy(chunk.data() + i, &head, 2); }
    }
    for (std::size_t offset = 0; offset < bytes; offset += chunk.size()) {
        d.copy_from_host(chunk.data(), std::min(chunk.size(), bytes - offset), offset);
    }
    return d;
}

// BF16 values in [-1, 1): random sign and mantissa over exponents 2^-4 .. 2^-1. With `spread` > 0 every run of 128
// values is scaled by its own 2^-s, s uniform in [0, spread] (rows whose norms differ by up to 2^spread).
inline DeviceBuffer bf16_values(std::size_t count, std::uint32_t seed, int spread = 0) {
    std::vector<std::uint16_t> host(count);
    std::mt19937 rng(seed);
    std::uint32_t shift = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (spread > 0 && i % 128 == 0) { shift = rng() % static_cast<std::uint32_t>(spread + 1); }
        const std::uint32_t r = rng();
        host[i] = static_cast<std::uint16_t>((r & 0x8000U) | ((0x7BU + ((r >> 8) & 3U) - shift) << 7) | (r & 0x7FU));
    }
    DeviceBuffer d(count * 2);
    d.copy_from_host(host.data(), count * 2);
    return d;
}

// FP32 values uniform in [lo, hi).
inline DeviceBuffer f32_values(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::vector<float> host(count);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : host) { v = dist(rng); }
    DeviceBuffer d(count * sizeof(float));
    d.copy_from_host(host.data(), d.bytes);
    return d;
}

// A GGML Q8_0 [n, k] weight over device blocks.
inline Weight q8_weight(int n, int k, const void* blocks) {
    const GgmlBlock block = ggml_block(QType::GGML_Q8_0);
    Weight w;
    w.payload       = blocks;
    w.payload_bytes = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k / block.values) * block.bytes;
    w.qtype         = QType::GGML_Q8_0;
    w.layout        = QuantLayout::GgmlBlocks;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata                              = blocks;
    w.group                              = static_cast<std::int32_t>(block.values);
    w.group_size                         = block.values;
    return w;
}

inline std::size_t q8_bytes(int n, int k) { return static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 32) * 34; }

// Random Q8_0 blocks, each scale 2^-8.
inline DeviceBuffer q8_blocks(int n, int k) { return filled(q8_bytes(n, k), 34, 0x1C00); }

// A stream's work captured once and replayed.
struct Graph {
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    Graph()                        = default;
    Graph(const Graph&)            = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph() {
        if (exec != nullptr) { cudaGraphExecDestroy(exec); }
        if (graph != nullptr) { cudaGraphDestroy(graph); }
    }
    void capture(cudaStream_t s, const std::function<void(cudaStream_t)>& body) {
        cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
        body(s);
        cuda_check(cudaStreamEndCapture(s, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    }
    // Kernel nodes (memcpy, memset, event and empty nodes are not counted).
    [[nodiscard]] std::size_t kernels() const {
        std::size_t n = 0;
        cuda_check(cudaGraphGetNodes(graph, nullptr, &n), "nodes");
        std::vector<cudaGraphNode_t> nodes(n);
        cuda_check(cudaGraphGetNodes(graph, nodes.data(), &n), "nodes");
        std::size_t count = 0;
        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type{};
            cuda_check(cudaGraphNodeGetType(node, &type), "node type");
            count += type == cudaGraphNodeTypeKernel ? 1 : 0;
        }
        return count;
    }
};

// Mean microseconds of stage `stage` in ops::stage_clock slots read back to the host ([2 stages + 1] words).
inline double stage_mean_us(const std::vector<std::uint64_t>& slots, int stage, int stages) {
    const std::uint64_t n = slots[static_cast<std::size_t>(stages + stage)];
    return n == 0 ? 0.0 : static_cast<double>(slots[static_cast<std::size_t>(stage)]) / static_cast<double>(n) * 1.0e-3;
}

} // namespace ninfer::test::decode_bench
