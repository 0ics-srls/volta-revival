// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The decode round's mix and routing stages on device 0: Qwen4-35B-A3B's forty layers at a verification call of T
// columns (4), each the ops Forward::layer_start and Forward::feed_forward_start run between its stage marks with
// serve.sh's options (--hc-int8 --moe-fused-route, moe-precast-input and shared-expert-stream from the profile):
//
//   mix      hyper_connection_mix (int8 copies) of the attention-side mixer, then hyper_connection_inject of the
//            mixer's output and hyper_connection_mix of the MLP-side mixer (S 4, H 2048, rank 256, both with their
//            injection rows)
//   routing  projection_fp32 of the BF16 router (256 rows and the shared-expert gate row), moe_route_dispatch_precast
//            (top 8, the A8 cast of the mixer's output in the same launch); the shared expert (Q8_0, I 512) forked to
//            a side stream once the mixer's output is written, as the forward forks it
//
// Every layer has its own mixers, router and shared expert (~13 MB; 535 MB a round, so L2 holds none of a layer's
// weights when it comes round again, as in the server); the residual is one buffer the layers update in turn. Routes:
//
//   today           the above
//   hc_fused_read   --hc-fused-read: the inject, the MLP-side mixer, the router, routing, dispatch and A8 cast in
//                   ops::hc_fused_read (three launches), the shared expert forked at its `mixed` event
//
// Each route is captured twice and replayed: with ops::stage_clock boundaries where NINFER_DECODE_STAGES marks the
// stages (mix twice a layer, routing once), and with one boundary around the forty layers (no markers: the figure the
// lever is judged by). Per route it prints the kernels a layer launches, mix and routing a round, and the round
// without markers; every route's outputs (the residual, the mixer's output and inject, the logits, routing, dispatch,
// route log, A8 planes and the shared expert's output of every layer) must equal today's bit for bit.
//
// Then today's route in a model of the layer's surroundings (GDN_MB streamed through L2 between the two mixers,
// EXPERTS_MB after the routing, then the wait for the peer's answer, due WAIT_US, 15 or 5 us after the experts),
// without and with NINFER_L2_PREFETCH_NEXT's prefetch of the next layer's mixers and router, placed as run 20261217-0836
// had it, as modes 1 and 2 have it now, and before the experts' read (overlapping their traffic): each stage with the
// marks, and the whole round without them. Last, one mixer call cold, warm and after ops::l2_prefetch, the prefetch's
// own time, and a fixed wait beside it (a kernel enqueued after a full-grid kernel of another stream starts only once
// that one ends; enqueued before it, it does not wait).
//
// Knobs: NINFER_TEST_HC_BENCH_COLUMNS (T, 4), NINFER_TEST_HC_BENCH_LAYERS (40), NINFER_TEST_HC_BENCH_REPLAYS (50; 1
// with no warm-up for a profiler), NINFER_TEST_HC_BENCH_ROUTES (a bit a route, today first: all),
// NINFER_TEST_HC_BENCH_GDN_MB (35), NINFER_TEST_HC_BENCH_EXPERTS_MB (30), NINFER_TEST_HC_BENCH_WAIT_US (40).

#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/l2_prefetch.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/projection_fp32.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/stage_clock.h"

#include "core/arena.h"
#include "core/weight.h"
#include "ops/decode_bench_common.h"
#include "ops/linear/ggml/ggml_tensor_core_sm70.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace ops = ninfer::ops;
namespace t   = ninfer::test;
using ninfer::DeviceBuffer;
using ninfer::DeviceSpan;
using ninfer::DType;
using ninfer::Tensor;
using ninfer::Weight;
using ninfer::WorkspaceArena;
using ninfer::test::decode_bench::bf16_values;
using ninfer::test::decode_bench::env_int;
using ninfer::test::decode_bench::f32_values;
using ninfer::test::decode_bench::filled;
using ninfer::test::decode_bench::Graph;
using ninfer::test::decode_bench::q8_blocks;
using ninfer::test::decode_bench::q8_weight;
using ninfer::test::decode_bench::stage_mean_us;

// Qwen4-35B-A3B's hyper-connections, router and shared expert.
constexpr int kHidden = 2048, kStreams = 4, kWidth = kStreams * kHidden, kRank = 256;
constexpr int kExperts = 256, kTopK = 8, kSharedI = 512;
constexpr float kEps = 1.0e-6F;

int failures = 0;

// Reads `words` 16-byte words (another stage's weights streaming through L2); writes only if their XOR is a value it
// never is with the zeroed buffer, so the reads stay.
__global__ void read_kernel(const uint4* __restrict__ data, std::size_t words, unsigned* __restrict__ sink) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < words;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = data[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9U) { *sink = acc; }
}

// One thread waiting `ns` on the global timer from when it starts.
__global__ void spin_kernel(unsigned long long ns) {
    unsigned long long start = 0, now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now - start < ns);
}

// The primary waiting for the peer: the answer is due `ns` after the request (*stamp, the time stamp_kernel wrote when
// the layer's own experts were done), however late this kernel starts; one thread, the rest of the card idle.
__global__ void stamp_kernel(unsigned long long* stamp) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*stamp));
}

__global__ void wait_until_kernel(const unsigned long long* stamp, unsigned long long ns) {
    const unsigned long long due = *stamp + ns;
    unsigned long long now       = 0;
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now < due);
}

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// An int8 hyper-connection matrix [n, k]: random codes, every scale 2^-8.
struct Int8Matrix {
    DeviceBuffer codes, scales;
    ops::HcInt8Weights view;
    Int8Matrix(int n, int k)
        : codes(filled(ops::hc_int8_code_bytes(n, k))), scales(filled(ops::hc_int8_scale_bytes(n, k), 2, 0x1C00)) {
        view = {static_cast<const std::int8_t*>(codes.p), static_cast<const std::uint16_t*>(scales.p), n, k};
    }
};

struct Mixer {
    DeviceBuffer norm_values;
    Tensor norm;
    Int8Matrix down{kRank + kStreams, kWidth}, up{kWidth, kRank};
    explicit Mixer(std::uint32_t seed) : norm_values(f32_values(kWidth, seed, 0.5F, 1.5F)) {
        norm = Tensor(norm_values.p, DType::FP32, {kWidth});
    }
};

struct Layer {
    Mixer attn, mlp;
    DeviceBuffer router_rows, shared_score_row, gate_blocks, up_blocks, down_blocks;
    Tensor router, shared_score;
    Weight gate, up, down;
    explicit Layer(std::uint32_t seed)
        : attn(seed + 1), mlp(seed + 2), router_rows(bf16_values(static_cast<std::size_t>(kHidden) * kExperts, seed + 3)),
          shared_score_row(bf16_values(kHidden, seed + 4)), gate_blocks(q8_blocks(kSharedI, kHidden)),
          up_blocks(q8_blocks(kSharedI, kHidden)), down_blocks(q8_blocks(kHidden, kSharedI)) {
        router       = Tensor(router_rows.p, DType::BF16, {kHidden, kExperts});
        shared_score = Tensor(shared_score_row.p, DType::BF16, {kHidden, 1});
        gate         = q8_weight(kSharedI, kHidden, gate_blocks.p);
        up           = q8_weight(kSharedI, kHidden, up_blocks.p);
        down         = q8_weight(kHidden, kSharedI, down_blocks.p);
    }
};

// A layer's outputs, kept for the comparison (each layer its own region of the workspace).
struct Outputs {
    Tensor xa, inject, inject_mlp, xm, logits, ids, weights, shared_gate, a8_codes, a8_scales, route_log;
    Tensor gate, up, shared;
    DeviceSpan dispatch_bytes;
    ops::MoeDispatch dispatch;
};

enum class Route { Today, FusedRead };
constexpr std::array<const char*, 2> kRouteNames = {"today", "hc_fused_read"};

struct Bench {
    int columns = 0;
    cudaStream_t stream = nullptr, side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    WorkspaceArena* work      = nullptr; // the main stream's scratch
    WorkspaceArena* side_work = nullptr; // the shared expert's, its own as the forward's carve is
    Tensor residual, y;
    mutable bool precast_missed = false; // moe_route_dispatch_precast left the A8 cast to the experts
};

// The shared expert on the side stream, as Forward::swiglu runs it (no LoRA, no --ggml-decode-mma).
void shared_expert(const Layer& l, Outputs& o, const Bench& b) {
    const cudaStream_t s = b.side;
    WorkspaceArena& work = *b.side_work;
    auto scope           = work.scope();
    if (b.columns <= ops::linear_pair_ggml_max_tokens(l.gate, l.up)) {
        ops::linear_pair(o.xm, l.gate, l.up, o.gate, o.up, s);
    } else if (!ops::detail::ggml_tensor_core_linear_pair(o.xm, l.gate, l.up, o.gate, o.up, &work, s)) {
        ops::linear(o.xm, l.gate, o.gate, ops::LinearPolicy::AllowA8, work, s);
        ops::linear(o.xm, l.up, o.up, ops::LinearPolicy::AllowA8, work, s);
    }
    if (!ops::linear_swiglu_q8_k512(o.gate, o.up, l.down, o.shared, s)) {
        Tensor product = work.alloc(DType::BF16, {kSharedI, b.columns});
        ops::silu_mul(o.gate, o.up, product, s);
        ops::linear(product, l.down, o.shared, ops::LinearPolicy::AllowA8, work, s);
    }
}

// One layer's mix and routing on b.stream; `mark(stage)` where the decode clock marks (1 mix, 2 routing), and
// `between()` after the attention-side mixer (where the layer's attention or GDN runs).
template <class Mark, class Between>
void run_layer(Route route, const Layer& l, Outputs& o, const Bench& b, Mark&& mark, Between&& between) {
    const cudaStream_t s = b.stream;
    WorkspaceArena& work = *b.work;
    Tensor residual      = b.residual;
    {
        auto scope = work.scope();
        ops::hyper_connection_mix(residual, l.attn.norm, l.attn.down.view, l.attn.up.view, kStreams, kRank, kEps, o.xa,
                                  &o.inject, work, s);
    }
    mark(1);
    between();
    const Tensor* rows[] = {&l.router, &l.shared_score};
    ops::MoeRouting routing{o.ids, o.weights, o.shared_gate};
    auto* log = static_cast<std::int32_t*>(o.route_log.data);
    if (route != Route::FusedRead) {
        {
            auto scope = work.scope();
            ops::hyper_connection_inject(b.y, o.inject, residual, s);
            ops::hyper_connection_mix(residual, l.mlp.norm, l.mlp.down.view, l.mlp.up.view, kStreams, kRank, kEps, o.xm,
                                      &o.inject, work, s);
        }
        mark(1);
        t::cuda_check(cudaEventRecord(b.fork, s), "fork");
        t::cuda_check(cudaStreamWaitEvent(b.side, b.fork, 0), "fork wait");
        shared_expert(l, o, b);
        ops::projection_fp32(o.xm, rows, o.logits, s);
        b.precast_missed |= !ops::moe_route_dispatch_precast(o.logits, kTopK, routing, o.dispatch, log, o.xm,
                                                             static_cast<std::int8_t*>(o.a8_codes.data),
                                                             static_cast<float*>(o.a8_scales.data), s);
        mark(2);
        return;
    }
    auto scope = work.scope();
    ops::HcFusedReadOutputs out{.x         = o.xm,
                                .inject    = o.inject_mlp,
                                .logits    = o.logits,
                                .routing   = routing,
                                .dispatch  = o.dispatch,
                                .route_log = log,
                                .a8_codes  = {o.a8_codes.data, o.a8_codes.bytes()},
                                .a8_scales = {o.a8_scales.data, o.a8_scales.bytes()}};
    WorkspaceArena held(work.alloc_bytes(ops::hc_fused_read_workspace_capacity_bytes(kStreams, kRank, b.columns)));
    ops::hc_fused_read(residual, b.y, o.inject, l.mlp.norm, l.mlp.down.view, l.mlp.up.view, kStreams, kRank, kEps, rows,
                       kTopK, out, held, s, b.fork);
    t::cuda_check(cudaStreamWaitEvent(b.side, b.fork, 0), "fork wait");
    shared_expert(l, o, b);
    mark(2);
}

int run() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    const int T       = env_int("NINFER_TEST_HC_BENCH_COLUMNS", 4, 1, 8);
    const int layers  = env_int("NINFER_TEST_HC_BENCH_LAYERS", 40, 1, 40);
    const int replays = env_int("NINFER_TEST_HC_BENCH_REPLAYS", 50, 1, 1000);
    const int routes  = env_int("NINFER_TEST_HC_BENCH_ROUTES", 3, 1, 3);
    const int warmup  = replays == 1 ? 0 : 5;

    int device = 0;
    t::cuda_check(cudaGetDevice(&device), "device");
    cudaDeviceProp prop{};
    t::cuda_check(cudaGetDeviceProperties(&prop, device), "properties");
    Bench b;
    b.columns = T;
    t::cuda_check(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking), "stream");
    t::cuda_check(cudaStreamCreateWithFlags(&b.side, cudaStreamNonBlocking), "side stream");
    t::cuda_check(cudaEventCreateWithFlags(&b.fork, cudaEventDisableTiming), "event");
    t::cuda_check(cudaEventCreateWithFlags(&b.join, cudaEventDisableTiming), "event");
    std::printf("bench: %s; %d layers, T %d, %d replays\n", prop.name, layers, T, replays);

    std::vector<std::unique_ptr<Layer>> stack;
    for (int i = 0; i < layers; ++i) { stack.push_back(std::make_unique<Layer>(static_cast<std::uint32_t>(100 + 13 * i))); }
    // The residual (and a pristine copy each route starts from), the mixer's output y the inject adds.
    const DeviceBuffer pristine = bf16_values(static_cast<std::size_t>(kWidth) * T, 7U);
    DeviceBuffer residual(pristine.bytes);
    const DeviceBuffer y = bf16_values(static_cast<std::size_t>(kHidden) * T, 8U);
    b.residual           = Tensor(residual.p, DType::BF16, {kWidth, T});
    b.y                  = Tensor(y.p, DType::BF16, {kHidden, T});
    t::cuda_synchronize();

    WorkspaceArena work(256ULL << 20), side_work(64ULL << 20);
    b.work      = &work;
    b.side_work = &side_work;
    std::vector<Outputs> outputs(static_cast<std::size_t>(layers));
    for (Outputs& o : outputs) {
        o.xa          = work.alloc(DType::BF16, {kHidden, T});
        o.inject      = work.alloc(DType::FP32, {kStreams, T});
        o.inject_mlp  = work.alloc(DType::FP32, {kStreams, T});
        o.xm          = work.alloc(DType::BF16, {kHidden, T});
        o.logits      = work.alloc(DType::FP32, {kExperts + 1, T});
        o.ids         = work.alloc(DType::I32, {kTopK, T});
        o.weights     = work.alloc(DType::FP32, {kTopK, T});
        o.shared_gate = work.alloc(DType::FP32, {T});
        o.a8_codes    = work.alloc(DType::I8, {kHidden, T});
        o.a8_scales   = work.alloc(DType::FP32, {kHidden / 32, T});
        o.route_log   = work.alloc(DType::I32, {kTopK, T});
        o.gate        = work.alloc(DType::BF16, {kSharedI, T});
        o.up          = work.alloc(DType::BF16, {kSharedI, T});
        o.shared      = work.alloc(DType::BF16, {kHidden, T});
        o.dispatch_bytes = work.alloc_bytes(ops::moe_dispatch_bytes(kExperts, kTopK * T));
        o.dispatch       = ops::carve_moe_dispatch(o.dispatch_bytes.data, kExperts, kTopK * T);
    }

    // Every layer's outputs that the routes must agree on, by name (the residual after the last layer, then each
    // output's bytes over the layers).
    constexpr std::array<const char*, 17> kParts = {"residual", "x (attention mixer)", "inject (MLP mixer)", "x (MLP mixer)",
                                                    "logits", "routing ids", "routing weights", "shared gate",
                                                    "A8 codes", "A8 scales", "route log", "shared expert",
                                                    "dispatch counts", "dispatch offsets", "dispatch entries",
                                                    "dispatch jobs", "dispatch job count"};
    using Snapshot = std::array<std::vector<std::uint8_t>, kParts.size()>;
    const auto snapshot = [&](Route route) {
        Snapshot parts;
        const auto add = [&](std::size_t part, const void* p, std::size_t n) {
            const auto host = t::from_device<std::uint8_t>(p, n);
            parts[part].insert(parts[part].end(), host.begin(), host.end());
        };
        add(0, residual.p, residual.bytes);
        for (const Outputs& o : outputs) {
            const Tensor& inject = route != Route::FusedRead ? o.inject : o.inject_mlp;
            std::size_t part     = 1;
            for (const Tensor* tensor : {&o.xa, &inject, &o.xm, &o.logits, &o.ids, &o.weights, &o.shared_gate,
                                         &o.a8_codes, &o.a8_scales, &o.route_log, &o.shared}) {
                add(part++, tensor->data, tensor->bytes());
            }
            add(part++, o.dispatch.counts, sizeof(std::int32_t) * kExperts);
            add(part++, o.dispatch.offsets, sizeof(std::int32_t) * (kExperts + 1));
            add(part++, o.dispatch.entries, sizeof(std::int32_t) * kTopK * T);
            // jobs holds job_count experts; the rest of the array is unspecified.
            const auto jobs = t::from_device<std::int32_t>(o.dispatch.job_count, 1);
            add(part++, o.dispatch.jobs, sizeof(std::int32_t) * static_cast<std::size_t>(std::clamp(jobs[0], 0, kExperts)));
            add(part, o.dispatch.job_count, sizeof(std::int32_t));
        }
        return parts;
    };
    // The parts of `got` that differ from `want`, each with its first differing byte.
    const auto differences = [&](const Snapshot& got, const Snapshot& want) {
        std::string out;
        for (std::size_t p = 0; p < kParts.size(); ++p) {
            const auto& a = got[p];
            const auto& w = want[p];
            if (a.size() != w.size()) {
                out += std::string(out.empty() ? "" : ", ") + kParts[p] + " (sizes)";
                continue;
            }
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (a[i] != w[i]) {
                    out += std::string(out.empty() ? "" : ", ") + kParts[p] + " (byte " + std::to_string(i) + " of " +
                           std::to_string(a.size()) + ")";
                    break;
                }
            }
        }
        return out;
    };

    constexpr int kStages = 3; // 0 between, 1 mix, 2 routing
    DeviceBuffer marked_slots(sizeof(std::uint64_t) * (2 * kStages + 1)), plain_slots(sizeof(std::uint64_t) * 5);
    auto* marked_clock = static_cast<std::uint64_t*>(marked_slots.p);
    auto* plain_clock  = static_cast<std::uint64_t*>(plain_slots.p);
    const auto replay = [&](Graph& g, DeviceBuffer& slots) {
        for (int i = 0; i < warmup; ++i) { t::cuda_check(cudaGraphLaunch(g.exec, b.stream), "launch"); }
        t::cuda_check(cudaMemsetAsync(slots.p, 0, slots.bytes, b.stream), "zero slots");
        for (int i = 0; i < replays; ++i) { t::cuda_check(cudaGraphLaunch(g.exec, b.stream), "launch"); }
        t::cuda_synchronize(b.stream);
        std::vector<std::uint64_t> host(slots.bytes / sizeof(std::uint64_t));
        slots.copy_to_host(host.data(), slots.bytes);
        return host;
    };
    // The side stream joins the main one once, after the last layer (the forward joins it after the experts).
    const auto join = [&](cudaStream_t s) {
        t::cuda_check(cudaEventRecord(b.join, b.side), "join");
        t::cuda_check(cudaStreamWaitEvent(s, b.join, 0), "join wait");
    };

    Snapshot reference;
    bool have_reference       = false;
    double reference_round_ms = 0.0;
    for (std::size_t r = 0; r < kRouteNames.size(); ++r) {
        if (((routes >> static_cast<int>(r)) & 1) == 0) { continue; }
        const auto route = static_cast<Route>(r);
        std::printf("bench: --- %s ---\n", kRouteNames[r]);
        const auto none    = [](int) {};
        const auto nothing = [] {};
        // One eager pass from the pristine residual (one-time setup outside any capture), then the outputs; the A8
        // planes cleared first, so a route that leaves them unwritten shows.
        t::cuda_check(cudaMemcpy(residual.p, pristine.p, pristine.bytes, cudaMemcpyDeviceToDevice), "reset");
        for (const Outputs& o : outputs) {
            t::cuda_check(cudaMemset(o.a8_codes.data, 0, o.a8_codes.bytes()), "clear");
            t::cuda_check(cudaMemset(o.a8_scales.data, 0, o.a8_scales.bytes()), "clear");
        }
        b.precast_missed = false;
        for (int i = 0; i < layers; ++i) {
            run_layer(route, *stack[static_cast<std::size_t>(i)], outputs[static_cast<std::size_t>(i)], b, none,
                      nothing);
        }
        join(b.stream);
        t::cuda_synchronize(b.stream);
        check(!b.precast_missed, std::string(kRouteNames[r]) + ": the routing launch left the A8 cast undone");
        const Snapshot got = snapshot(route);
        Graph one;
        one.capture(b.stream, [&](cudaStream_t s) {
            run_layer(route, *stack[0], outputs[0], b, none, nothing);
            join(s);
        });
        Graph marked, plain;
        marked.capture(b.stream, [&](cudaStream_t s) {
            for (int i = 0; i < layers; ++i) {
                ops::stage_clock(marked_clock, 0, kStages, s);
                run_layer(route, *stack[static_cast<std::size_t>(i)], outputs[static_cast<std::size_t>(i)], b,
                          [&](int stage) { ops::stage_clock(marked_clock, stage, kStages, s); }, nothing);
            }
            join(s);
        });
        plain.capture(b.stream, [&](cudaStream_t s) {
            ops::stage_clock(plain_clock, 0, 2, s);
            for (int i = 0; i < layers; ++i) {
                run_layer(route, *stack[static_cast<std::size_t>(i)], outputs[static_cast<std::size_t>(i)], b, none,
                          nothing);
            }
            ops::stage_clock(plain_clock, 1, 2, s);
            join(s);
        });
        const auto marked_host = replay(marked, marked_slots);
        const auto plain_host  = replay(plain, plain_slots);
        // Per round of 40 layers: a stage's mean per occurrence times its occurrences a round.
        const double scale     = 40.0 / layers;
        const double mix_ms    = stage_mean_us(marked_host, 1, kStages) * static_cast<double>(marked_host[kStages + 1]) /
                              replays * scale * 1.0e-3;
        const double routing_ms = stage_mean_us(marked_host, 2, kStages) * static_cast<double>(marked_host[kStages + 2]) /
                                  replays * scale * 1.0e-3;
        const double round_ms = stage_mean_us(plain_host, 1, 2) * scale * 1.0e-3;
        std::printf("bench: %s: %zu kernels a layer (the shared expert's included); with the markers mix %.3f ms, "
                    "routing %.3f ms a round of 40 layers; without them mix + routing %.3f ms a round (%.2f us a "
                    "layer)\n",
                    kRouteNames[r], one.kernels(), mix_ms, routing_ms, round_ms, round_ms * 1.0e3 / 40.0);
        if (!have_reference) {
            reference          = got;
            have_reference     = true;
            reference_round_ms = round_ms;
        } else {
            const std::string differ = differences(got, reference);
            check(differ.empty(), std::string(kRouteNames[r]) + ": outputs differ from the first route's: " + differ);
            std::printf("bench: %s: outputs %s the first route's bit for bit; %.3f ms a round saved without markers\n",
                        kRouteNames[r], differ.empty() ? "equal" : "DIFFER from", reference_round_ms - round_ms);
        }
    }
    // The layer's surroundings: after the attention-side mixer the layer's attention or GDN streams its weights through
    // L2 (a read of GDN_MB), after the routing the primary's experts do (EXPERTS_MB) and then it waits for the peer
    // (one thread, the rest of the card idle, until WAIT_US after the experts: the peer's answer is due then however
    // late the wait kernel starts, as cpu_wait_kernel ends when it lands). With NINFER_L2_PREFETCH_NEXT's prefetch the
    // next layer's mixers, their norms and its router are read into L2 on a side stream during that wait
    // (ops::l2_prefetch, as Forward::moe_finish runs it). Both are timed with the same marks, and without any.
    const int gdn_mb     = env_int("NINFER_TEST_HC_BENCH_GDN_MB", 35, 0, 200);
    const int experts_mb = env_int("NINFER_TEST_HC_BENCH_EXPERTS_MB", 30, 0, 200);
    const int wait_us    = env_int("NINFER_TEST_HC_BENCH_WAIT_US", 40, 0, 1000);
    constexpr std::size_t kThrashBytes = 512ULL << 20;
    DeviceBuffer thrash(kThrashBytes), sink(sizeof(unsigned));
    thrash.fill(0);
    int sms = 0;
    t::cuda_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "sms");
    cudaStream_t prefetch_stream = nullptr;
    cudaEvent_t prefetch_fork = nullptr, prefetch_join = nullptr;
    t::cuda_check(cudaStreamCreateWithFlags(&prefetch_stream, cudaStreamNonBlocking), "prefetch stream");
    t::cuda_check(cudaEventCreateWithFlags(&prefetch_fork, cudaEventDisableTiming), "event");
    t::cuda_check(cudaEventCreateWithFlags(&prefetch_join, cudaEventDisableTiming), "event");
    std::size_t thrash_at  = 0;
    const auto thrash_read = [&](int mb, cudaStream_t s) {
        if (mb == 0) { return; }
        const std::size_t bytes = static_cast<std::size_t>(mb) << 20;
        if (thrash_at + bytes > kThrashBytes) { thrash_at = 0; }
        read_kernel<<<4 * sms, 256, 0, s>>>(
            reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(thrash.p) + thrash_at), bytes / 16,
            static_cast<unsigned*>(sink.p));
        t::cuda_check(cudaGetLastError(), "thrash read");
        thrash_at += bytes;
    };
    const auto weights_of = [](const Layer& l) {
        return std::array<ops::L2PrefetchRange, 12>{{{l.attn.norm_values.p, l.attn.norm_values.bytes},
                                                     {l.mlp.norm_values.p, l.mlp.norm_values.bytes},
                                                     {l.attn.down.codes.p, l.attn.down.codes.bytes},
                                                     {l.attn.down.scales.p, l.attn.down.scales.bytes},
                                                     {l.attn.up.codes.p, l.attn.up.codes.bytes},
                                                     {l.attn.up.scales.p, l.attn.up.scales.bytes},
                                                     {l.mlp.down.codes.p, l.mlp.down.codes.bytes},
                                                     {l.mlp.down.scales.p, l.mlp.down.scales.bytes},
                                                     {l.mlp.up.codes.p, l.mlp.up.codes.bytes},
                                                     {l.mlp.up.scales.p, l.mlp.up.scales.bytes},
                                                     {l.router_rows.p, l.router_rows.bytes},
                                                     {l.shared_score_row.p, l.shared_score_row.bytes}}};
    };
    // Model stages: 0 between (the GDN read, and a join that outlasts the wait: the server's next PLE or mix), 1 mix,
    // 2 routing, 3 the experts' read, 4 the wait.
    constexpr int kModelStages = 5;
    DeviceBuffer model_slots(sizeof(std::uint64_t) * (2 * kModelStages + 1)), whole_slots(sizeof(std::uint64_t) * 5);
    DeviceBuffer stamp_word(sizeof(unsigned long long));
    auto* stamp       = static_cast<unsigned long long*>(stamp_word.p);
    auto* model_clock = static_cast<std::uint64_t*>(model_slots.p);
    auto* whole_clock = static_cast<std::uint64_t*>(whole_slots.p);
    // Where the prefetch is forked, enqueued and joined:
    //   today          none
    //   run 0836       forked after the experts, its read enqueued ahead of the wait, joined after the wait (ef3a8e1)
    //   mode 1         forked after the experts, its read enqueued after the wait kernel (Forward::moe_finish now),
    //                  joined after the wait (after the combine)
    //   mode 2         the same, joined where the next layer forks its own (NINFER_L2_PREFETCH_NEXT=2)
    //   at the publish forked before the experts' read, joined after the wait: the read overlaps the experts' traffic
    enum class Placement { None, Run0836, Mode1, Mode2, AtPublish };
    constexpr std::array<const char*, 5> kModels = {"today", "run 0836", "mode 1", "mode 2", "at the publish"};
    // A round in the surroundings (ms a round of 40 layers): the stages with the decode clock's marks, and the whole
    // round (the layers with their surroundings, waits included) without them.
    struct ModelRound {
        double between_ms, mix_ms, routing_ms, experts_ms, wait_ms, whole_ms;
    };
    const auto model_round = [&](int gdn, int experts, int wait, Placement placement) -> ModelRound {
        const auto read = [&](int i) {
            t::cuda_check(cudaStreamWaitEvent(prefetch_stream, prefetch_fork, 0), "prefetch fork wait");
            ops::l2_prefetch(weights_of(*stack[static_cast<std::size_t>((i + 1) % layers)]), 2 * sms, prefetch_stream);
        };
        const auto fork = [&](cudaStream_t s, int i) {
            t::cuda_check(cudaEventRecord(prefetch_fork, s), "prefetch fork");
            read(i);
        };
        const bool after_wait = placement == Placement::Mode1 || placement == Placement::Mode2;
        const auto join_prefetch = [&](cudaStream_t s) {
            t::cuda_check(cudaEventRecord(prefetch_join, prefetch_stream), "prefetch join");
            t::cuda_check(cudaStreamWaitEvent(s, prefetch_join, 0), "prefetch join wait");
        };
        // One round of the layers in their surroundings; `mark(stage)` where the decode clock marks (0 between).
        const auto round = [&](cudaStream_t s, const std::function<void(int)>& mark) {
            bool open = false;
            for (int i = 0; i < layers; ++i) {
                mark(0);
                run_layer(
                    Route::Today, *stack[static_cast<std::size_t>(i)], outputs[static_cast<std::size_t>(i)], b, mark,
                    [&] {
                        thrash_read(gdn, s);
                        mark(0);
                    });
                if (placement == Placement::AtPublish) { fork(s, i); }
                thrash_read(experts, s);
                mark(3);
                stamp_kernel<<<1, 1, 0, s>>>(stamp);
                t::cuda_check(cudaGetLastError(), "stamp");
                if (placement == Placement::Run0836) { fork(s, i); }
                if (after_wait) {
                    if (open) { join_prefetch(s); } // mode 2: the previous layer's, at this fork
                    t::cuda_check(cudaEventRecord(prefetch_fork, s), "prefetch fork");
                    open = placement == Placement::Mode2;
                }
                wait_until_kernel<<<1, 1, 0, s>>>(stamp, static_cast<unsigned long long>(wait) * 1000ULL);
                t::cuda_check(cudaGetLastError(), "wait");
                mark(4); // the forward's PeerWait mark: a join that outlasts the wait falls in the next stage
                if (after_wait) { read(i); }
                if (placement != Placement::None && placement != Placement::Mode2) { join_prefetch(s); }
            }
            if (open) { join_prefetch(s); }
            join(s);
        };
        thrash_at = 0;
        Graph marked, whole;
        marked.capture(b.stream, [&](cudaStream_t s) {
            round(s, [&](int stage) { ops::stage_clock(model_clock, stage, kModelStages, s); });
        });
        thrash_at = 0;
        whole.capture(b.stream, [&](cudaStream_t s) {
            ops::stage_clock(whole_clock, 0, 2, s);
            round(s, [](int) {});
            ops::stage_clock(whole_clock, 1, 2, s);
        });
        const auto marked_host = replay(marked, model_slots);
        const auto whole_host  = replay(whole, whole_slots);
        const double scale     = 40.0 / layers;
        const auto ms = [&](std::uint64_t ns) { return static_cast<double>(ns) / replays * scale * 1.0e-6; };
        return {ms(marked_host[0]), ms(marked_host[1]), ms(marked_host[2]), ms(marked_host[3]), ms(marked_host[4]),
                stage_mean_us(whole_host, 1, 2) * scale * 1.0e-3};
    };
    // With the stand-ins and the peer's answer 40 us after the experts, then after 15 and 5 (shorter than the prefetch:
    // its cost where a layer hardly waits). A single layer has no next layer to prefetch (it would read its own
    // weights): no model then, nor the probe.
    struct Surroundings {
        int gdn, experts, wait;
    };
    const bool model = layers >= 2;
    const std::vector<Surroundings> places =
        model ? std::vector<Surroundings>{{gdn_mb, experts_mb, wait_us}, {gdn_mb, experts_mb, 15},
                                          {gdn_mb, experts_mb, 5}}
              : std::vector<Surroundings>{};
    if (!model) { std::printf("bench: the surroundings model and the probe need two layers or more\n"); }
    for (const Surroundings& at : places) {
        std::printf("bench: --- in the layer's surroundings: GDN %d MB, experts %d MB, the peer's answer %d us after "
                    "the experts ---\n",
                    at.gdn, at.experts, at.wait);
        std::array<ModelRound, kModels.size()> rounds{};
        for (std::size_t m = 0; m < kModels.size(); ++m) {
            rounds[m]           = model_round(at.gdn, at.experts, at.wait, static_cast<Placement>(m));
            const ModelRound& r = rounds[m];
            const ModelRound& o = rounds[0];
            std::printf("bench: %-14s with the marks, change from today: between %+.3f, mix %+.3f, routing %+.3f, "
                        "experts %+.3f, wait %+.3f ms; the whole round without marks %.3f ms (%.3f saved)\n",
                        kModels[m], r.between_ms - o.between_ms, r.mix_ms - o.mix_ms, r.routing_ms - o.routing_ms,
                        r.experts_ms - o.experts_ms, r.wait_ms - o.wait_ms, r.whole_ms, o.whole_ms - r.whole_ms);
        }
    }
    // One attention-side mixer call of layer 0 on its own: cold (after 256 MB read elsewhere), warm (right after the
    // cold call: its weights in L2), and after the same 256 MB and an ops::l2_prefetch of its weights.
    if (model) {
        const Layer& l   = *stack[0];
        Outputs& o       = outputs[0];
        const auto mixer = [&](cudaStream_t s) {
            auto scope = work.scope();
            ops::hyper_connection_mix(b.residual, l.attn.norm, l.attn.down.view, l.attn.up.view, kStreams, kRank, kEps,
                                      o.xa, &o.inject, work, s);
        };
        const std::array<ops::L2PrefetchRange, 5> ranges = {{{l.attn.down.codes.p, l.attn.down.codes.bytes},
                                                              {l.attn.down.scales.p, l.attn.down.scales.bytes},
                                                              {l.attn.up.codes.p, l.attn.up.codes.bytes},
                                                              {l.attn.up.scales.p, l.attn.up.scales.bytes},
                                                              {l.attn.norm_values.p, l.attn.norm_values.bytes}}};
        mixer(b.stream);
        t::cuda_synchronize(b.stream);
        // 0 between, 1 cold, 2 warm, 3 prefetched, 4 a layer's prefetch, 5 a 30 MB read, 6 a 40 us wait, 7 the wait
        // with the prefetch forked beside it and joined after, 8..10 the wait beside other work (below), 11 the wait
        // enqueued before the prefetch
        constexpr int kProbe = 12;
        DeviceBuffer probe_slots(sizeof(std::uint64_t) * (2 * kProbe + 1));
        auto* probe = static_cast<std::uint64_t*>(probe_slots.p);
        thrash_at   = 0;
        Graph g;
        g.capture(b.stream, [&](cudaStream_t s) {
            thrash_read(256, s);
            ops::stage_clock(probe, 0, kProbe, s);
            mixer(s);
            ops::stage_clock(probe, 1, kProbe, s);
            mixer(s);
            ops::stage_clock(probe, 2, kProbe, s);
            thrash_read(256, s);
            ops::l2_prefetch(ranges, 2 * sms, s);
            ops::stage_clock(probe, 0, kProbe, s);
            mixer(s);
            ops::stage_clock(probe, 3, kProbe, s);
            thrash_read(256, s);
            ops::stage_clock(probe, 0, kProbe, s);
            ops::l2_prefetch(weights_of(*stack[0]), 2 * sms, s);
            ops::stage_clock(probe, 4, kProbe, s);
            thrash_read(30, s);
            ops::stage_clock(probe, 5, kProbe, s);
            spin_kernel<<<1, 1, 0, s>>>(40000ULL);
            ops::stage_clock(probe, 6, kProbe, s);
            thrash_read(256, s);
            ops::stage_clock(probe, 0, kProbe, s);
            t::cuda_check(cudaEventRecord(prefetch_fork, s), "prefetch fork");
            t::cuda_check(cudaStreamWaitEvent(prefetch_stream, prefetch_fork, 0), "prefetch fork wait");
            ops::l2_prefetch(weights_of(*stack[0]), 2 * sms, prefetch_stream);
            spin_kernel<<<1, 1, 0, s>>>(40000ULL);
            t::cuda_check(cudaEventRecord(prefetch_join, prefetch_stream), "prefetch join");
            t::cuda_check(cudaStreamWaitEvent(s, prefetch_join, 0), "prefetch join wait");
            ops::stage_clock(probe, 7, kProbe, s);
            // Beside the same wait: a 13 us one-thread wait, a 10 MB read, the prefetch on a quarter of its grid.
            const auto beside = [&](int stage, const std::function<void(cudaStream_t)>& work) {
                ops::stage_clock(probe, 0, kProbe, s);
                t::cuda_check(cudaEventRecord(prefetch_fork, s), "fork");
                t::cuda_check(cudaStreamWaitEvent(prefetch_stream, prefetch_fork, 0), "fork wait");
                work(prefetch_stream);
                spin_kernel<<<1, 1, 0, s>>>(40000ULL);
                t::cuda_check(cudaEventRecord(prefetch_join, prefetch_stream), "join");
                t::cuda_check(cudaStreamWaitEvent(s, prefetch_join, 0), "join wait");
                ops::stage_clock(probe, stage, kProbe, s);
            };
            beside(8, [](cudaStream_t p) { spin_kernel<<<1, 1, 0, p>>>(13000ULL); });
            beside(9, [&](cudaStream_t p) { thrash_read(10, p); });
            beside(10, [&](cudaStream_t p) { ops::l2_prefetch(weights_of(*stack[0]), sms / 2, p); });
            // The same fork, but the wait enqueued before the prefetch.
            ops::stage_clock(probe, 0, kProbe, s);
            t::cuda_check(cudaEventRecord(prefetch_fork, s), "fork");
            spin_kernel<<<1, 1, 0, s>>>(40000ULL);
            t::cuda_check(cudaStreamWaitEvent(prefetch_stream, prefetch_fork, 0), "fork wait");
            ops::l2_prefetch(weights_of(*stack[0]), 2 * sms, prefetch_stream);
            t::cuda_check(cudaEventRecord(prefetch_join, prefetch_stream), "join");
            t::cuda_check(cudaStreamWaitEvent(s, prefetch_join, 0), "join wait");
            ops::stage_clock(probe, 11, kProbe, s);
        });
        const auto host = replay(g, probe_slots);
        std::printf("bench: one attention-side mixer call: cold %.2f us, warm %.2f us, after ops::l2_prefetch %.2f us\n",
                    stage_mean_us(host, 1, kProbe), stage_mean_us(host, 2, kProbe), stage_mean_us(host, 3, kProbe));
        std::printf("bench: ops::l2_prefetch of a layer's mixers, norms and router (%.2f MB): %.2f us; a 30 MB read: "
                    "%.2f us\n",
                    [&] {
                        double bytes = 0.0;
                        for (const auto& r : weights_of(*stack[0])) { bytes += static_cast<double>(r.bytes); }
                        return bytes * 1.0e-6;
                    }(),
                    stage_mean_us(host, 4, kProbe), stage_mean_us(host, 5, kProbe));
        std::printf("bench: a 40 us wait: %.2f us alone, %.2f us with the prefetch forked beside it, %.2f beside a 13 us "
                    "wait, %.2f beside a 10 MB read, %.2f beside the prefetch on %d CTAs, %.2f enqueued before the "
                    "prefetch\n",
                    stage_mean_us(host, 6, kProbe), stage_mean_us(host, 7, kProbe), stage_mean_us(host, 8, kProbe),
                    stage_mean_us(host, 9, kProbe), stage_mean_us(host, 10, kProbe), sms / 2,
                    stage_mean_us(host, 11, kProbe));
    }
    cudaEventDestroy(prefetch_fork);
    cudaEventDestroy(prefetch_join);
    cudaStreamDestroy(prefetch_stream);
    cudaEventDestroy(b.fork);
    cudaEventDestroy(b.join);
    cudaStreamDestroy(b.side);
    cudaStreamDestroy(b.stream);
    std::printf("%s\n", failures == 0 ? "hc route decode bench: PASS" : "hc route decode bench: FAIL");
    return failures == 0 ? 0 : 1;
}

} // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "hc route decode bench: threw: %s\n", error.what());
        return 1;
    }
}
