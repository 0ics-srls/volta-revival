// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The decode round's attention stage at 469k on device 0: Qwen4-35B-A3B's ten QSA layers, each the op sequence of
// Forward::attention's single-sequence path (src/models/qwen4_exp/execution/forward.cpp) at the model's shapes:
//
//   q_gate   linear Q8_0 [8192, 2048]               split    split_rows into query and gate
//   kv       linear_pair Q8_0 [512, 2048] x 2       index    projection_bf16_split BF16 [512 + 128, 2048]
//   norm     rmsnorm_pair_rope (D 256, rotary 64)   append   kv_cache_append (Int8Group64)
//   pool     qsa_pool_keys                          iquery   qsa_index_query
//   select   qsa_select_blocks (envelope 524,288)   attend   qsa_attention (16 Q heads, 2 KV heads)
//   gate     sigmoid_mul                            o_proj   linear Q8_0 [2048, 4096]
//
// Every layer has its own weights, KV cache (random Int8Group64 codes over 524,288 rows, a shuffled page table shared
// by the layers as the sequence's is), pooled index keys (random, so each column selects 512 scattered blocks) and
// tail; T verification columns at positions 469,000 .. 469,000 + T - 1. Before each layer a kernel reads 256 MiB,
// which leaves L2 full of clean lines of other data, as the GDN layers' and experts' weight reads between two attention
// layers do (a memset would leave it dirty, and the layer would pay the write-back of what it evicts: +29.5 us a layer
// on the 4090). Two graphs of the ten layers are replayed:
//
//   - the layer graph, one ops::stage_clock boundary after the layer (as NINFER_DECODE_STAGES marks the stage): the
//     layer's time, the figure to set against the server's attention stage (1.52 ms a round at 469k = 152 us a layer);
//   - the op graph, a boundary after every op: each op's time (a boundary costs its own small kernel, so these add up
//     to a little more than the layer).
//
// Per op it prints the kernels it launches (its graph's nodes), its mean time, its bytes and their floor at the card's
// measured copy bandwidth. It runs today's route, then NINFER_QSA_PARALLEL_FILTER=1 (forced on in the process), whose
// selections, counts and layer outputs must equal today's bit for bit, and prints what it saves. It checks the
// selection (512 ascending blocks below n a column) and that the output is finite. Knobs:
// NINFER_TEST_QSA_BENCH_COLUMNS (T, 4), NINFER_TEST_QSA_BENCH_LAYERS (10), NINFER_TEST_QSA_BENCH_REPLAYS (50; 1 with no
// warm-up for a profiler), NINFER_TEST_QSA_BENCH_CONTEXT (469,000), NINFER_TEST_QSA_BENCH_KEY_SPREAD (0: the pooled
// keys' norms within 4x of each other; s: over 2^s more).

#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rows.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/stage_clock.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/weight.h"
#include "ops/linear/ggml/ggml_tensor_core_sm70.h"
#include "ops/op_tester.h"
#include "ops/qsa/launch.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ops = ninfer::ops;
namespace t   = ninfer::test;
using ninfer::DeviceBuffer;
using ninfer::DeviceExecutionView;
using ninfer::DType;
using ninfer::KvCacheStorage;
using ninfer::PagedKVLayerView;
using ninfer::QType;
using ninfer::Tensor;
using ninfer::Weight;
using ninfer::WorkspaceArena;

// Qwen4-35B-A3B's attention and indexer.
constexpr int kHidden = 2048, kHeads = 16, kKvHeads = 2, kD = 256, kRotary = 64;
constexpr int kQueryWidth = kHeads * kD, kKeyWidth = kKvHeads * kD;
constexpr int kDi = 128, kIndexHeads = 4, kR = 4, kTop = 512, kPage = 64;
constexpr std::uint32_t kEnvelope = 524288; // serve.sh's --max-context
constexpr int kPages              = static_cast<int>(kEnvelope) / kPage;
constexpr float kTheta = 1.0e7F, kEps = 1.0e-6F;
constexpr std::size_t kFlushBytes = 256ULL << 20;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

int env_int(const char* name, int fallback, int lo, int hi) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    const int n = std::atoi(value);
    if (n < lo || n > hi) { throw std::invalid_argument(std::string(name) + " out of range"); }
    return n;
}

ops::QsaIndexerGeometry geometry() {
    return {.index_heads      = kIndexHeads,
            .index_head_dim   = kDi,
            .rotary_dim       = 64,
            .block_tokens     = kR,
            .budget_tokens    = 2048,
            .theta            = kTheta,
            .eps              = kEps,
            .unit_offset_norm = false};
}

// Random bytes, made once and copied over every buffer (the bench needs distinct addresses, not distinct values).
const std::vector<std::uint8_t>& noise() {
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
DeviceBuffer filled(std::size_t bytes, std::size_t stride = 0, std::uint16_t head = 0) {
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
// values (one pooled key) is scaled by its own 2^-s, s uniform in [0, spread]: the keys' norms then differ by up to
// 2^spread, so their scores spread over that many octaves instead of crowding a few.
DeviceBuffer bf16_values(std::size_t count, std::uint32_t seed, int spread = 0) {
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

Weight q8_weight(int n, int k, const void* blocks) {
    const ninfer::GgmlBlock block = ninfer::ggml_block(QType::GGML_Q8_0);
    Weight w;
    w.payload       = blocks;
    w.payload_bytes = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k / block.values) * block.bytes;
    w.qtype         = QType::GGML_Q8_0;
    w.layout        = ninfer::QuantLayout::GgmlBlocks;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata                              = blocks;
    w.group                              = static_cast<std::int32_t>(block.values);
    w.group_size                         = block.values;
    return w;
}

std::size_t q8_bytes(int n, int k) { return static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 32) * 34; }

// One attention layer's parameters and state.
struct Layer {
    DeviceBuffer query_gate_blocks, key_blocks, value_blocks, output_blocks;
    DeviceBuffer index_query_rows, index_key_rows;
    DeviceBuffer query_norm, key_norm, index_query_norm, index_key_norm;
    DeviceBuffer k_codes, v_codes, k_scales, v_scales, pooled, tail;
    Weight query_gate, key, value, output;
    Tensor index_query, index_key, q_norm, k_norm, iq_norm, ik_norm, pooled_pages, tail_tensor;
    PagedKVLayerView cache;
};

std::unique_ptr<Layer> make_layer(int index, const Tensor& block_table, int spread) {
    auto l                 = std::make_unique<Layer>();
    const auto seed        = static_cast<std::uint32_t>(1000 + 17 * index);
    constexpr std::uint16_t kScale = 0x1C00; // 2^-8 in FP16
    l->query_gate_blocks = filled(q8_bytes(2 * kQueryWidth, kHidden), 34, kScale);
    l->key_blocks        = filled(q8_bytes(kKeyWidth, kHidden), 34, kScale);
    l->value_blocks      = filled(q8_bytes(kKeyWidth, kHidden), 34, kScale);
    l->output_blocks     = filled(q8_bytes(kHidden, kQueryWidth), 34, kScale);
    l->query_gate        = q8_weight(2 * kQueryWidth, kHidden, l->query_gate_blocks.p);
    l->key               = q8_weight(kKeyWidth, kHidden, l->key_blocks.p);
    l->value             = q8_weight(kKeyWidth, kHidden, l->value_blocks.p);
    l->output            = q8_weight(kHidden, kQueryWidth, l->output_blocks.p);
    l->index_query_rows  = bf16_values(static_cast<std::size_t>(kIndexHeads) * kDi * kHidden, seed + 1);
    l->index_key_rows    = bf16_values(static_cast<std::size_t>(kDi) * kHidden, seed + 2);
    l->index_query       = Tensor(l->index_query_rows.p, DType::BF16, {kHidden, kIndexHeads * kDi});
    l->index_key         = Tensor(l->index_key_rows.p, DType::BF16, {kHidden, kDi});
    l->query_norm        = bf16_values(kD, seed + 3);
    l->key_norm          = bf16_values(kD, seed + 4);
    l->index_query_norm  = bf16_values(kDi, seed + 5);
    l->index_key_norm    = bf16_values(kDi, seed + 6);
    l->q_norm            = Tensor(l->query_norm.p, DType::BF16, {kD});
    l->k_norm            = Tensor(l->key_norm.p, DType::BF16, {kD});
    l->iq_norm           = Tensor(l->index_query_norm.p, DType::BF16, {kDi});
    l->ik_norm           = Tensor(l->index_key_norm.p, DType::BF16, {kDi});
    const std::size_t rows = static_cast<std::size_t>(kPages) * kKvHeads * kPage;
    l->k_codes  = filled(rows * kD);
    l->v_codes  = filled(rows * kD);
    l->k_scales = filled(rows * (kD / 64) * 2, 2, kScale);
    l->v_scales = filled(rows * (kD / 64) * 2, 2, kScale);
    l->pooled   = bf16_values(static_cast<std::size_t>(kDi / kR) * kPage * kPages, seed + 7, spread);
    l->tail     = bf16_values(static_cast<std::size_t>(kDi) * (kR - 1), seed + 8);
    l->pooled_pages = Tensor(l->pooled.p, DType::BF16, {kDi / kR, kPage, 1, kPages});
    l->tail_tensor  = Tensor(l->tail.p, DType::BF16, {kDi, kR - 1});
    l->cache.k_pages       = Tensor(l->k_codes.p, DType::I8, {kD, kPage, kKvHeads, kPages});
    l->cache.v_pages       = Tensor(l->v_codes.p, DType::I8, {kD, kPage, kKvHeads, kPages});
    l->cache.k_scale_pages = Tensor(l->k_scales.p, DType::FP16, {kD / 64, kPage, kKvHeads, kPages});
    l->cache.v_scale_pages = Tensor(l->v_scales.p, DType::FP16, {kD / 64, kPage, kKvHeads, kPages});
    l->cache.block_table   = block_table;
    l->cache.head_dim      = kD;
    l->cache.num_kv_heads  = kKvHeads;
    l->cache.storage       = KvCacheStorage::Int8Group64;
    return l;
}

// Reads `words` 16-byte words; writes only if their XOR is a value it never is with this buffer, so the reads stay.
__global__ void read_kernel(const uint4* __restrict__ data, std::size_t words, unsigned* __restrict__ sink) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = data[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9U) { *sink = acc; }
}

// The ops of the stage, in order (stage 0 is the L2 flush before a layer).
constexpr std::array<const char*, 13> kStages = {"flush",  "q_gate", "split",  "kv",     "index",
                                                 "norm",   "append", "pool",   "iquery", "select",
                                                 "attend", "gate",   "o_proj"};
constexpr int kOps = static_cast<int>(kStages.size()) - 1;

struct Call {
    int columns = 0, context = 0;
    Tensor x, positions, rope, block_start_rope, block_table;
    DeviceExecutionView execution{};
    WorkspaceArena* work = nullptr;
};

// The temporaries of one layer's call, from the workspace as Forward::attention takes them.
struct Temporaries {
    Tensor qg, q, gate, k, v, iq, ik, qn, kn, selected, counts, out, y;
};

// Runs op `op` (1..kOps) of layer `l` on `s`, as Forward::attention's single-sequence path does.
void run_op(int op, Layer& l, const Call& c, Temporaries& tmp, cudaStream_t s) {
    const int T              = c.columns;
    const DeviceExecutionView ex = c.execution.on_stream(s);
    WorkspaceArena& work     = *c.work;
    switch (op) {
    case 1: ops::linear(c.x, l.query_gate, tmp.qg, ops::LinearPolicy::AllowA8, work, s); break;
    case 2: {
        Tensor qf = tmp.q.view({kD, kHeads * T}), gf = tmp.gate.view({kD, kHeads * T});
        Tensor* parts[] = {&qf, &gf};
        ops::split_rows(tmp.qg.view({2 * kD, kHeads * T}), parts, s);
        break;
    }
    case 3: {
        Tensor kf = tmp.k.view({kKeyWidth, T}), vf = tmp.v.view({kKeyWidth, T});
        if (T <= ops::linear_pair_ggml_max_tokens(l.key, l.value)) {
            ops::linear_pair(c.x, l.key, l.value, kf, vf, s);
        } else if (!ops::detail::ggml_tensor_core_linear_pair(c.x, l.key, l.value, kf, vf, &work, s)) {
            ops::linear(c.x, l.key, kf, ops::LinearPolicy::AllowA8, work, s);
            ops::linear(c.x, l.value, vf, ops::LinearPolicy::AllowA8, work, s);
        }
        break;
    }
    case 4: {
        const Tensor* rows[] = {&l.index_query, &l.index_key};
        Tensor iqf           = tmp.iq.view({kIndexHeads * kDi, T});
        if (!ops::projection_bf16_split_supported(T, kHidden)) {
            throw std::invalid_argument("the bench takes the one-launch index projection (T <= 8)");
        }
        ops::projection_bf16_split(c.x, rows, iqf, tmp.ik, s);
        break;
    }
    case 5:
        ops::rmsnorm_pair_rope(tmp.q, l.q_norm, tmp.qn, tmp.k, l.k_norm, tmp.kn, kEps, c.rope, kRotary, kTheta, ex);
        break;
    case 6: ops::kv_cache_append(tmp.kn, tmp.v, c.positions, l.cache, s); break;
    case 7:
        ops::qsa_pool_keys(tmp.ik, c.positions, c.rope, c.block_start_rope, l.ik_norm, geometry(), c.block_table,
                           l.tail_tensor, l.pooled_pages, s);
        break;
    case 8: ops::qsa_index_query(c.rope, l.iq_norm, geometry(), tmp.iq, s); break;
    case 9:
        ops::qsa_select_blocks(tmp.iq, c.positions, c.block_table, l.pooled_pages, geometry(), {kEnvelope}, work,
                               tmp.selected, tmp.counts, ex,
                               std::min(static_cast<std::uint32_t>(c.context + T), kEnvelope));
        break;
    case 10:
        ops::qsa_attention(tmp.qn, c.positions, tmp.selected, tmp.counts, {kD, kHeads, kKvHeads}, geometry(),
                           static_cast<float>(1.0 / std::sqrt(static_cast<double>(kD))), l.cache, work, tmp.out, ex);
        break;
    case 11: ops::sigmoid_mul(tmp.gate, tmp.out, s); break;
    case 12: ops::linear(tmp.out.view({kQueryWidth, T}), l.output, tmp.y, ops::LinearPolicy::AllowA8, work, s); break;
    default: throw std::logic_error("no such op");
    }
}

// Bytes op `op` must move from DRAM at least (weights, the cache rows it reads, the pooled keys it scans).
double op_bytes(int op, int columns, int context) {
    const double T = columns;
    switch (op) {
    case 1: return static_cast<double>(q8_bytes(2 * kQueryWidth, kHidden));
    case 3: return 2.0 * static_cast<double>(q8_bytes(kKeyWidth, kHidden));
    case 4: return 2.0 * (kIndexHeads + 1) * kDi * kHidden;
    case 9: return static_cast<double>(context / kR) * kDi * 2.0; // the pooled keys of the complete blocks
    case 10: return T * kKvHeads * (kTop * kR + kR - 1) * (2.0 * kD + 2.0 * (kD / 64) * 2.0);
    case 12: return static_cast<double>(q8_bytes(kHidden, kQueryWidth));
    default: return 0.0;
    }
}

// Device-to-device copy bandwidth (read + write bytes per second) of a 512 MiB copy: the floor's rate.
double copy_bandwidth(cudaStream_t s) {
    constexpr std::size_t kBytes = 512ULL << 20;
    DeviceBuffer a(kBytes), b(kBytes);
    a.fill(1);
    cudaEvent_t begin = nullptr, end = nullptr;
    t::cuda_check(cudaEventCreate(&begin), "event");
    t::cuda_check(cudaEventCreate(&end), "event");
    float best = 1.0e9F;
    for (int i = 0; i < 6; ++i) {
        t::cuda_check(cudaEventRecord(begin, s), "record");
        t::cuda_check(cudaMemcpyAsync(b.p, a.p, kBytes, cudaMemcpyDeviceToDevice, s), "copy");
        t::cuda_check(cudaEventRecord(end, s), "record");
        t::cuda_check(cudaEventSynchronize(end), "sync");
        float ms = 0.0F;
        t::cuda_check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
        if (i > 0) { best = std::min(best, ms); }
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    return 2.0 * static_cast<double>(kBytes) / (static_cast<double>(best) * 1.0e-3);
}

// The selection's work depends on its scores: its 2048-bin histogram (the score's top 11 order bits, 8 bins an octave)
// finds the bin holding the 512th score; the scores in that bin are the candidates a radix select orders, from a
// 4096-key buffer when they fit, else by walking all of the column's scores again on every radix digit. Per column of
// layer 0, from the device's index queries and pooled keys scored on the host (FP32, close to the kernel's): the
// threshold bin's population.
void report_threshold_bins(const Layer& l, const Temporaries& m, const std::vector<std::int32_t>& table, int columns,
                           int context) {
    const auto pooled = t::from_device<std::uint16_t>(l.pooled.p, l.pooled.bytes / 2);
    const auto iq     = t::from_device<std::uint16_t>(m.iq.data, static_cast<std::size_t>(kDi) * kIndexHeads * columns);
    for (int c = 0; c < columns; ++c) {
        const int n = (context + c + 1) / kR;
        std::array<float, kIndexHeads * kDi> q{};
        for (std::size_t i = 0; i < q.size(); ++i) {
            q[i] = t::bf16_to_f32(iq[static_cast<std::size_t>(c) * q.size() + i]);
        }
        std::vector<std::uint32_t> hist(2048, 0);
        for (int b = 0; b < n; ++b) {
            const int token        = kR * b;
            const std::size_t base = static_cast<std::size_t>(kDi / kR) * kPage *
                                         static_cast<std::size_t>(table[static_cast<std::size_t>(token / kPage)]) +
                                     static_cast<std::size_t>(kDi / kR) * static_cast<std::size_t>(token % kPage);
            float score = 0.0F;
            for (int h = 0; h < kIndexHeads; ++h) {
                float dot = 0.0F;
                for (int d = 0; d < kDi; ++d) {
                    dot += q[static_cast<std::size_t>(h * kDi + d)] * t::bf16_to_f32(pooled[base + static_cast<std::size_t>(d)]);
                }
                score += std::max(dot, 0.0F);
            }
            score /= std::sqrt(static_cast<float>(kDi));
            std::uint32_t bits = 0;
            std::memcpy(&bits, &score, 4);
            ++hist[((bits ^ 0x80000000U) >> 20) & 2047U];
        }
        std::uint32_t above = 0;
        int bin             = 2047;
        while (bin > 0 && above + hist[static_cast<std::size_t>(bin)] < static_cast<std::uint32_t>(kTop)) {
            above += hist[static_cast<std::size_t>(bin)];
            --bin;
        }
        const std::uint32_t in_bin = hist[static_cast<std::size_t>(bin)];
        std::printf("bench: column %d: %d blocks; the 512th score's bin holds %u scores (%u above it): %s\n", c, n,
                    in_bin, above, in_bin <= 4096 ? "buffered candidates" : "over the 4096 buffer, walks every score");
    }
}

struct Graph {
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() {
        if (exec != nullptr) { cudaGraphExecDestroy(exec); }
        if (graph != nullptr) { cudaGraphDestroy(graph); }
    }
    void capture(cudaStream_t s, const std::function<void(cudaStream_t)>& body) {
        t::cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "begin capture");
        body(s);
        t::cuda_check(cudaStreamEndCapture(s, &graph), "end capture");
        t::cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    }
    [[nodiscard]] std::size_t nodes() const {
        std::size_t n = 0;
        t::cuda_check(cudaGraphGetNodes(graph, nullptr, &n), "nodes");
        return n;
    }
};

int run() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    // serve.sh's switch for the selection (a decode at 469k never takes the dense path it shortcuts).
    check(setenv("NINFER_QSA_SKIP_DENSE_HIST", "1", 0) == 0, "setenv");
    const int T       = env_int("NINFER_TEST_QSA_BENCH_COLUMNS", 4, 1, 8);
    const int layers  = env_int("NINFER_TEST_QSA_BENCH_LAYERS", 10, 1, 10);
    const int replays = env_int("NINFER_TEST_QSA_BENCH_REPLAYS", 50, 1, 1000);
    const int context = env_int("NINFER_TEST_QSA_BENCH_CONTEXT", 469000, 4096, static_cast<int>(kEnvelope) - 8);
    const int spread  = env_int("NINFER_TEST_QSA_BENCH_KEY_SPREAD", 0, 0, 8);
    const int warmup  = replays == 1 ? 0 : 5;

    int device = 0, sms = 0;
    t::cuda_check(cudaGetDevice(&device), "device");
    t::cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "sms");
    cudaDeviceProp prop{};
    t::cuda_check(cudaGetDeviceProperties(&prop, device), "properties");
    cudaStream_t stream = nullptr;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const double bandwidth = copy_bandwidth(stream);
    std::printf("bench: %s, %d SMs, copy bandwidth %.0f GB/s; %d layers, T %d at positions %d.., envelope %u, "
                "%d replays, pooled keys spread over %d octaves\n",
                prop.name, sms, bandwidth * 1.0e-9, layers, T, context, kEnvelope, replays, spread);

    // The sequence's page table (shared by its layers), shuffled as a pool hands pages out.
    std::vector<std::int32_t> table(kPages);
    std::iota(table.begin(), table.end(), 0);
    std::mt19937 rng(7U);
    std::shuffle(table.begin(), table.end(), rng);
    DeviceBuffer d_table = t::to_device(table);
    std::vector<std::int32_t> positions(static_cast<std::size_t>(T)), rope(3 * static_cast<std::size_t>(T));
    for (int i = 0; i < T; ++i) {
        positions[static_cast<std::size_t>(i)] = context + i;
        for (int a = 0; a < 3; ++a) { rope[static_cast<std::size_t>(a * T + i)] = context + i; }
    }
    const int block_start = context - context % kR;
    DeviceBuffer d_positions = t::to_device(positions), d_rope = t::to_device(rope);
    DeviceBuffer d_block_rope = t::to_device(std::vector<std::int32_t>{block_start, block_start, block_start});
    DeviceBuffer d_x          = bf16_values(static_cast<std::size_t>(kHidden) * T, 99U);
    DeviceBuffer flush(kFlushBytes), sink(sizeof(unsigned));
    flush.fill(0);
    const auto evict = [&](cudaStream_t s) {
        read_kernel<<<4 * sms, 256, 0, s>>>(static_cast<const uint4*>(flush.p), kFlushBytes / sizeof(uint4),
                                            static_cast<unsigned*>(sink.p));
        t::cuda_check(cudaGetLastError(), "flush");
    };

    Call call;
    call.columns          = T;
    call.context          = context;
    call.x                = Tensor(d_x.p, DType::BF16, {kHidden, T});
    call.positions        = Tensor(d_positions.p, DType::I32, {T});
    call.rope             = Tensor(d_rope.p, DType::I32, {T, 3});
    call.block_start_rope = Tensor(d_block_rope.p, DType::I32, {3});
    call.block_table      = Tensor(d_table.p, DType::I32, {kPages});
    call.execution        = DeviceExecutionView{stream, sms};

    std::vector<std::unique_ptr<Layer>> stack;
    for (int i = 0; i < layers; ++i) { stack.push_back(make_layer(i, call.block_table, spread)); }
    t::cuda_synchronize();

    // Each layer's temporaries stay allocated (a layer's own region), so a replay reads what the capture wrote.
    WorkspaceArena work(512ULL << 20);
    call.work = &work;
    std::vector<Temporaries> tmp(static_cast<std::size_t>(layers));
    for (auto& m : tmp) {
        m.qg       = work.alloc(DType::BF16, {2 * kQueryWidth, T});
        m.q        = work.alloc(DType::BF16, {kD, kHeads, T});
        m.gate     = work.alloc(DType::BF16, {kD, kHeads, T});
        m.k        = work.alloc(DType::BF16, {kD, kKvHeads, T});
        m.v        = work.alloc(DType::BF16, {kD, kKvHeads, T});
        m.iq       = work.alloc(DType::BF16, {kDi, kIndexHeads, T});
        m.ik       = work.alloc(DType::BF16, {kDi, T});
        m.qn       = work.alloc(DType::BF16, {kD, kHeads, T});
        m.kn       = work.alloc(DType::BF16, {kD, kKvHeads, T});
        m.selected = work.alloc(DType::I32, {kTop, T});
        m.counts   = work.alloc(DType::I32, {T});
        m.out      = work.alloc(DType::BF16, {kD, kHeads, T});
        m.y        = work.alloc(DType::BF16, {kHidden, T});
    }
    // Every layer's outputs of a run: selections, counts and the projected output, for the bit-for-bit comparison.
    const auto snapshot = [&] {
        std::vector<std::uint8_t> bytes;
        for (const Temporaries& m : tmp) {
            for (const Tensor* part : {&m.selected, &m.counts, &m.y}) {
                const auto host = t::from_device<std::uint8_t>(part->data, part->bytes());
                bytes.insert(bytes.end(), host.begin(), host.end());
            }
        }
        return bytes;
    };
    // Stage-clock slots: [2 stages + 1] each.
    constexpr int kStageCount = static_cast<int>(kStages.size());
    DeviceBuffer op_slots(sizeof(std::uint64_t) * (2 * kStageCount + 1));
    DeviceBuffer layer_slots(sizeof(std::uint64_t) * 5);
    auto* op_clock    = static_cast<std::uint64_t*>(op_slots.p);
    auto* layer_clock = static_cast<std::uint64_t*>(layer_slots.p);
    const auto replay = [&](Graph& g, DeviceBuffer& slots) {
        for (int i = 0; i < warmup; ++i) { t::cuda_check(cudaGraphLaunch(g.exec, stream), "launch"); }
        t::cuda_check(cudaMemsetAsync(slots.p, 0, slots.bytes, stream), "zero slots");
        for (int i = 0; i < replays; ++i) { t::cuda_check(cudaGraphLaunch(g.exec, stream), "launch"); }
        t::cuda_synchronize(stream);
        std::vector<std::uint64_t> host(slots.bytes / sizeof(std::uint64_t));
        slots.copy_to_host(host.data(), slots.bytes);
        return host;
    };
    const auto mean_us = [](const std::vector<std::uint64_t>& h, int stage, int stages) {
        const std::uint64_t n = h[static_cast<std::size_t>(stages + stage)];
        return n == 0 ? 0.0 : static_cast<double>(h[static_cast<std::size_t>(stage)]) / static_cast<double>(n) * 1.0e-3;
    };

    // One measurement of the route the process takes now: the layer's time (returned with the select's) and the table.
    const auto measure = [&]() -> std::pair<double, double> {
        // The ops' own scratch comes after the temporaries, released at the end of each op as in the forward. One
        // eager pass first: the kernels' one-time setup (shared-memory attributes) happens outside any capture.
        for (int i = 0; i < layers; ++i) {
            for (int op = 1; op <= kOps; ++op) {
                auto scope = work.scope();
                run_op(op, *stack[static_cast<std::size_t>(i)], call, tmp[static_cast<std::size_t>(i)], stream);
            }
        }
        t::cuda_synchronize(stream);
        // Kernels each op launches (its graph alone, layer 0).
        std::array<std::size_t, kStages.size()> kernels{};
        for (int op = 1; op <= kOps; ++op) {
            auto scope = work.scope();
            Graph g;
            g.capture(stream, [&](cudaStream_t s) { run_op(op, *stack[0], call, tmp[0], s); });
            kernels[static_cast<std::size_t>(op)] = g.nodes();
        }
        Graph per_op, per_layer;
        per_op.capture(stream, [&](cudaStream_t s) {
            for (int i = 0; i < layers; ++i) {
                evict(s);
                ops::stage_clock(op_clock, 0, kStageCount, s);
                for (int op = 1; op <= kOps; ++op) {
                    auto scope = work.scope();
                    run_op(op, *stack[static_cast<std::size_t>(i)], call, tmp[static_cast<std::size_t>(i)], s);
                    ops::stage_clock(op_clock, op, kStageCount, s);
                }
            }
        });
        per_layer.capture(stream, [&](cudaStream_t s) {
            for (int i = 0; i < layers; ++i) {
                evict(s);
                ops::stage_clock(layer_clock, 0, 2, s);
                for (int op = 1; op <= kOps; ++op) {
                    auto scope = work.scope();
                    run_op(op, *stack[static_cast<std::size_t>(i)], call, tmp[static_cast<std::size_t>(i)], s);
                }
                ops::stage_clock(layer_clock, 1, 2, s);
            }
        });
        const std::vector<std::uint64_t> layer_host = replay(per_layer, layer_slots);
        const std::vector<std::uint64_t> op_host    = replay(per_op, op_slots);
        const double layer_us                       = mean_us(layer_host, 1, 2);
        std::printf("bench: layer %.1f us (one boundary a layer, as the decode clock); x10 layers = %.3f ms a round; "
                    "server's stage 1.52 ms = 152 us a layer\n",
                    layer_us, layer_us * 10.0e-3);
        double sum_us = 0.0, floor_sum_us = 0.0;
        std::size_t kernel_sum = 0;
        std::printf("bench: %-7s %8s %9s %10s %9s\n", "op", "kernels", "us", "MB", "floor us");
        for (int op = 1; op <= kOps; ++op) {
            const double us    = mean_us(op_host, op, kStageCount);
            const double bytes = op_bytes(op, T, context);
            const double floor = bytes / bandwidth * 1.0e6;
            sum_us += us;
            floor_sum_us += floor;
            kernel_sum += kernels[static_cast<std::size_t>(op)];
            std::printf("bench: %-7s %8zu %9.1f %10.2f %9.1f\n", kStages[static_cast<std::size_t>(op)],
                        kernels[static_cast<std::size_t>(op)], us, bytes * 1.0e-6, floor);
        }
        std::printf("bench: %-7s %8zu %9.1f %10s %9.1f (a boundary after every op: %d clock kernels more a layer)\n",
                    "sum", kernel_sum, sum_us, "", floor_sum_us, kOps - 1);
        return {layer_us, mean_us(op_host, 9, kStageCount)};
    };

    // Today's route, then the lever (forced on in this process), whose outputs must equal today's bit for bit.
    ops::detail::qsa_parallel_filter_force(0);
    std::printf("bench: --- today ---\n");
    const auto [today_layer_us, today_select_us] = measure();
    const std::vector<std::uint8_t> reference    = snapshot();
    report_threshold_bins(*stack[0], tmp[0], table, T, context);
    ops::detail::qsa_parallel_filter_force(1);
    std::printf("bench: --- NINFER_QSA_PARALLEL_FILTER=1 ---\n");
    const auto [lever_layer_us, lever_select_us] = measure();
    const bool same = snapshot() == reference;
    check(same, "NINFER_QSA_PARALLEL_FILTER=1: outputs differ from today's");
    std::printf("bench: NINFER_QSA_PARALLEL_FILTER=1: outputs (selections, counts, layer outputs) %s today's bit for "
                "bit; select %.1f -> %.1f us, layer %.1f -> %.1f us: %.1f us a layer, %.3f ms a round of 10 layers\n",
                same ? "equal" : "DIFFER from", today_select_us, lever_select_us, today_layer_us, lever_layer_us,
                today_layer_us - lever_layer_us, (today_layer_us - lever_layer_us) * 10.0e-3);
    ops::detail::qsa_parallel_filter_force(-1);

    // The selection: count 512 a column, strictly ascending ids below n; the output finite.
    for (int i = 0; i < layers; ++i) {
        const Temporaries& m = tmp[static_cast<std::size_t>(i)];
        const auto counts    = t::from_device<std::int32_t>(m.counts.data, static_cast<std::size_t>(T));
        const auto selected  = t::from_device<std::int32_t>(m.selected.data, static_cast<std::size_t>(kTop) * T);
        for (int c = 0; c < T; ++c) {
            check(counts[static_cast<std::size_t>(c)] == kTop, "layer " + std::to_string(i) + " count");
            const std::int32_t* ids = selected.data() + static_cast<std::size_t>(c) * kTop;
            bool ascending          = ids[0] >= 0;
            for (int j = 1; j < kTop; ++j) { ascending = ascending && ids[j] > ids[j - 1]; }
            check(ascending && ids[kTop - 1] < (context + c + 1) / kR, "layer " + std::to_string(i) + " selection");
        }
        const auto y = t::from_device<std::uint16_t>(m.y.data, static_cast<std::size_t>(kHidden) * T);
        check(std::all_of(y.begin(), y.end(), [](std::uint16_t h) { return (h & 0x7F80U) != 0x7F80U; }),
              "layer " + std::to_string(i) + " output finite");
    }
    cudaStreamDestroy(stream);
    std::printf("%s\n", failures == 0 ? "qsa decode bench: PASS" : "qsa decode bench: FAIL");
    return failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "qsa decode bench: threw: %s\n", error.what());
        return 1;
    }
}
