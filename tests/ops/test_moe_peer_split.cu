// ops::moe_peer_split and ops::moe_peer_place (NINFER_PEER_PREFILL, the peer's share of a wide call) against a host
// oracle, bit for bit, at Qwen4-35B-A3B's E = 256, k = 8, H = 2048: the packed columns in ascending order, their
// peer ids (-1 for a slot of the primary) and weights, the gathered x, the rewritten routing (a peer slot's id -1,
// weight 1 for a column's first peer slot and 0 for the others); then the placement of the peer's sums into the
// outputs, and ops::moe_combine over the result against its FP32 fma chain. Widths 17 to 16,384 with no expert, one
// in three, a random two in five and every expert resident; then the resident share (1, 50 and 100 percent of the
// resident pairs, whole experts the busiest first: the fixtures' handed_residents states the choice); plus the
// refusals.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "offloaded_moe_fixtures.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr int kH = om::kQwen4A3bShape.hidden;
constexpr int kExperts = 256, kTopK = 8;

void cuda_ok(cudaError_t e, const char* what) { check(e == cudaSuccess, std::string("CUDA ") + what + ": " + cudaGetErrorString(e)); }

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
    std::vector<T> out(count);
    cuda_ok(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
}

template <class T>
void upload(void* device, const std::vector<T>& host) {
    cuda_ok(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

// BF16 values in [-2, 2) from a hash of the index and `seed`: the outputs of a 16,384-column call are 268M values,
// too many for a normal distribution's draws.
void fill_values(std::vector<std::uint16_t>& out, std::uint32_t seed) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U ^ seed;
        h ^= h >> 15;
        h *= 2246822519U;
        h ^= h >> 13;
        out[i] = bf16_bits(static_cast<float>(h & 0xFFFFU) / 16384.0F - 2.0F);
    }
}

struct Residency {
    const char* name;
    int every; // 0: none resident, 1: all, n: every n-th; -1: random two in five
};

void run_case(int columns, const Residency& residency, int resident_percent, std::mt19937& rng) {
    const std::string where = std::string(residency.name) + " resident, " + std::to_string(resident_percent) +
                              "% of the resident pairs handed, T=" + std::to_string(columns);
    const std::size_t T = static_cast<std::size_t>(columns), K = kTopK, H = kH;
    // Routing from random logits (moe_route: the ids the forward sees).
    std::normal_distribution<float> normal(0.0F, 2.0F);
    std::vector<float> logits(static_cast<std::size_t>(kExperts + 1) * T);
    for (auto& v : logits) { v = normal(rng); }
    DeviceBuffer d_logits(logits.size() * 4), d_ids(K * T * 4), d_weights(K * T * 4), d_gate(T * 4);
    upload(d_logits.p, logits);
    ops::MoeRouting routing{Tensor(d_ids.p, DType::I32, {kTopK, columns}), Tensor(d_weights.p, DType::FP32, {kTopK, columns}),
                            Tensor(d_gate.p, DType::FP32, {columns})};
    ops::moe_route(Tensor(d_logits.p, DType::FP32, {kExperts + 1, columns}), kTopK, routing, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "route");
    const auto ids     = download<std::int32_t>(d_ids.p, K * T);
    const auto weights = download<float>(d_weights.p, K * T);

    std::vector<std::int32_t> frames(kExperts, -1);
    std::bernoulli_distribution two_in_five(0.4);
    for (int e = 0; e < kExperts; ++e) {
        const bool resident = residency.every < 0 ? two_in_five(rng) : residency.every > 0 && e % residency.every == 0;
        if (resident) { frames[static_cast<std::size_t>(e)] = e; }
    }
    DeviceBuffer d_frames(frames.size() * 4);
    upload(d_frames.p, frames);
    std::uniform_int_distribution<std::uint32_t> seed;
    std::vector<std::uint16_t> xs(H * T);
    fill_values(xs, seed(rng));
    DeviceBuffer d_x(xs.size() * 2), d_exchange(xs.size() * 2), d_split(ops::moe_peer_split_bytes(kTopK, columns));
    upload(d_x.p, xs);
    cuda_ok(cudaMemset(d_exchange.p, 0xFF, d_exchange.bytes), "poison the exchange");
    cuda_ok(cudaMemset(d_split.p, 0xA5, d_split.bytes), "poison the split");
    const ops::MoePeerSplit split = ops::carve_moe_peer_split(d_split.p, kTopK, columns);
    Tensor exchange(d_exchange.p, DType::BF16, {kH, columns});
    ops::moe_peer_split(Tensor(d_x.p, DType::BF16, {kH, columns}), routing, static_cast<const std::int32_t*>(d_frames.p),
                        kExperts, split, exchange, nullptr, resident_percent);
    cuda_ok(cudaDeviceSynchronize(), "peer split");

    // The oracle: the peer's experts (the non-resident ones and the resident share), columns in ascending order,
    // those with a peer slot packed.
    const auto hand        = handed_residents(ids, frames, resident_percent);
    const auto peer_expert = [&](std::int32_t id) {
        return id >= 0 && id < kExperts && (frames[static_cast<std::size_t>(id)] < 0 || hand[static_cast<std::size_t>(id)] != 0);
    };
    std::size_t handed = 0, resident_pairs = 0;
    for (const std::int32_t id : ids) {
        if (id >= 0 && frames[static_cast<std::size_t>(id)] >= 0) {
            ++resident_pairs;
            handed += hand[static_cast<std::size_t>(id)];
        }
    }
    check(resident_percent > 0 || handed == 0, where + ": a resident expert was handed at 0%");
    check(resident_percent < 100 || handed == resident_pairs, where + ": not every resident pair was handed at 100%");
    check(handed * 100 >= static_cast<std::size_t>(resident_percent) * resident_pairs,
          where + ": fewer resident pairs handed than the percent");
    std::vector<std::int32_t> packed;
    for (std::size_t t = 0; t < T; ++t) {
        bool any = false;
        for (std::size_t k = 0; k < K; ++k) { any = any || peer_expert(ids[t * K + k]); }
        if (any) { packed.push_back(static_cast<std::int32_t>(t)); }
    }
    const std::size_t n = packed.size();
    const auto count    = download<std::int32_t>(split.count, 1);
    check(count[0] == static_cast<std::int32_t>(n), where + ": the packed column count differs");
    if (n > 0) {
        const auto got_columns = download<std::int32_t>(split.columns, n);
        const auto got_ids     = download<std::int32_t>(split.ids, n * K);
        const auto got_weights = download<float>(split.weights, n * K);
        const auto got_x       = download<std::uint16_t>(d_exchange.p, n * H);
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t t = static_cast<std::size_t>(packed[j]);
            check(got_columns[j] == packed[j], where + ": packed column " + std::to_string(j) + " is the wrong column");
            for (std::size_t k = 0; k < K; ++k) {
                const std::int32_t id = ids[t * K + k];
                check(got_ids[j * K + k] == (peer_expert(id) ? id : -1), where + ": a packed id differs");
                check(std::memcmp(&got_weights[j * K + k], &weights[t * K + k], 4) == 0, where + ": a packed weight differs");
            }
            check(std::memcmp(got_x.data() + j * H, xs.data() + t * H, H * 2) == 0,
                  where + ": packed column " + std::to_string(j) + "'s x differs");
        }
    }
    const auto new_ids     = download<std::int32_t>(d_ids.p, K * T);
    const auto new_weights = download<float>(d_weights.p, K * T);
    for (std::size_t t = 0; t < T; ++t) {
        bool placed = false;
        for (std::size_t k = 0; k < K; ++k) {
            const std::size_t e = t * K + k;
            if (peer_expert(ids[e])) {
                check(new_ids[e] == -1 && new_weights[e] == (placed ? 0.0F : 1.0F), where + ": a peer slot's routing was not rewritten");
                placed = true;
            } else {
                check(new_ids[e] == ids[e] && std::memcmp(&new_weights[e], &weights[e], 4) == 0,
                      where + ": a slot of the primary's routing changed");
            }
        }
    }

    // The peer's sums placed: the outputs of the primary's slots are random (as its experts would leave them), those
    // of the peer slots poisoned (the dispatch skipped them).
    std::vector<std::uint16_t> outputs(H * K * T);
    fill_values(outputs, seed(rng));
    for (std::size_t e = 0; e < K * T; ++e) {
        if (peer_expert(ids[e])) { std::fill_n(outputs.begin() + static_cast<std::ptrdiff_t>(e * H), H, std::uint16_t{0xFFFF}); }
    }
    std::vector<std::uint16_t> sums(n * H);
    fill_values(sums, seed(rng));
    DeviceBuffer d_outputs(outputs.size() * 2);
    upload(d_outputs.p, outputs);
    if (n > 0) { cuda_ok(cudaMemcpy(d_exchange.p, sums.data(), sums.size() * 2, cudaMemcpyHostToDevice), "sums"); }
    Tensor out(d_outputs.p, DType::BF16, {kH, kTopK * columns});
    ops::moe_peer_place(split, exchange, kTopK, out, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "peer place");
    const auto placed_outputs = download<std::uint16_t>(d_outputs.p, outputs.size());
    std::vector<std::size_t> row(T, SIZE_MAX); // a column's packed index
    for (std::size_t j = 0; j < n; ++j) { row[static_cast<std::size_t>(packed[j])] = j; }
    for (std::size_t t = 0; t < T; ++t) {
        bool first = true;
        for (std::size_t k = 0; k < K; ++k) {
            const std::uint16_t* got = placed_outputs.data() + (t * K + k) * H;
            if (!peer_expert(ids[t * K + k])) {
                check(std::memcmp(got, outputs.data() + (t * K + k) * H, H * 2) == 0, where + ": an output of the primary changed");
                continue;
            }
            if (first) {
                check(std::memcmp(got, sums.data() + row[t] * H, H * 2) == 0, where + ": a peer sum is not in its first slot");
            } else {
                for (std::size_t h = 0; h < H; ++h) { check(got[h] == 0, where + ": another peer slot's output is not zero"); }
            }
            first = false;
        }
    }

    // The combine over the rewritten routing: FP32 fma chain in slot order, then the shared term, rounded once.
    std::vector<std::uint16_t> shared(H * T);
    fill_values(shared, seed(rng));
    std::vector<float> gates(T);
    for (auto& v : gates) { v = std::fabs(normal(rng)); }
    DeviceBuffer d_shared(shared.size() * 2), d_y(shared.size() * 2);
    upload(d_shared.p, shared);
    upload(d_gate.p, gates);
    Tensor y(d_y.p, DType::BF16, {kH, columns});
    ops::moe_combine(out, routing, Tensor(d_shared.p, DType::BF16, {kH, columns}), y, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "combine");
    const auto got_y = download<std::uint16_t>(d_y.p, shared.size());
    for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t h = 0; h < H; ++h) {
            float sum = 0.0F;
            for (std::size_t k = 0; k < K; ++k) {
                sum = std::fma(new_weights[t * K + k], bf16_value(placed_outputs[(t * K + k) * H + h]), sum);
            }
            sum = std::fma(gates[t], bf16_value(shared[t * H + h]), sum);
            check(got_y[t * H + h] == bf16_bits(sum), where + ": the combine over the placed sums differs from its FP32 chain");
        }
    }
    std::printf("%-12s %3d%% resident T=%-5d %6zu columns to the peer (%zu of %zu resident pairs): split, gather, place "
                "and combine bit for bit\n",
                residency.name, resident_percent, columns, n, handed, resident_pairs);
}

template <class F>
bool refuses(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void refusals() {
    constexpr int T = 32;
    DeviceBuffer ids(kTopK * T * 4), weights(kTopK * T * 4), gate(T * 4), x(kH * T * 2), exchange(kH * T * 2),
        frames(2048 * 4), split_bytes(ops::moe_peer_split_bytes(kTopK, T)), outputs(kH * kTopK * T * 2);
    ops::MoeRouting routing{Tensor(ids.p, DType::I32, {kTopK, T}), Tensor(weights.p, DType::FP32, {kTopK, T}),
                            Tensor(gate.p, DType::FP32, {T})};
    const auto split = ops::carve_moe_peer_split(split_bytes.p, kTopK, T);
    const Tensor xt(x.p, DType::BF16, {kH, T});
    Tensor ex(exchange.p, DType::BF16, {kH, T});
    Tensor narrow(exchange.p, DType::BF16, {kH, T - 1});
    const auto* f = static_cast<const std::int32_t*>(frames.p);
    check(refuses([&] { ops::moe_peer_split(xt, routing, f, 1025, split, ex, nullptr); }), "1,025 experts were accepted");
    check(refuses([&] { ops::moe_peer_split(xt, routing, nullptr, kExperts, split, ex, nullptr); }), "a null frame table was accepted");
    check(refuses([&] { ops::moe_peer_split(xt, routing, f, kExperts, split, narrow, nullptr); }),
          "an exchange narrower than the call was accepted");
    const Tensor misaligned(static_cast<std::uint8_t*>(x.p) + 2, DType::BF16, {kH, T - 1});
    ops::MoeRouting short_routing{Tensor(ids.p, DType::I32, {kTopK, T - 1}), Tensor(weights.p, DType::FP32, {kTopK, T - 1}),
                                  Tensor(gate.p, DType::FP32, {T - 1})};
    check(refuses([&] { ops::moe_peer_split(misaligned, short_routing, f, kExperts, split, ex, nullptr); }),
          "a misaligned x was accepted");
    check(refuses([&] { ops::moe_peer_split(xt, short_routing, f, kExperts, split, ex, nullptr); }),
          "routing of another width was accepted");
    Tensor out(outputs.p, DType::BF16, {kH, kTopK * T});
    check(refuses([&] { ops::moe_peer_place(split, narrow, kTopK, out, nullptr); }), "place: a narrow exchange was accepted");
    check(refuses([&] { ops::moe_peer_place(split, ex, 0, out, nullptr); }), "place: top_k 0 was accepted");
    check(refuses([&] { (void)ops::moe_peer_split_bytes(17, T); }), "split bytes: top_k 17 was accepted");
    check(refuses([&] { ops::moe_peer_split(xt, routing, f, kExperts, split, ex, nullptr, 101); }),
          "a resident share of 101% was accepted");
    std::puts("refusals: ok");
}

} // namespace

int main() {
    int devices = 0;
    check(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "no usable CUDA device");
    std::mt19937 rng(20261215);
    const Residency residencies[] = {{"none", 0}, {"one in three", 3}, {"two in five", -1}, {"all", 1}};
    for (const int columns : {17, 64, 1000, 4097, 16384}) {
        for (const Residency& r : residencies) { run_case(columns, r, 0, rng); }
    }
    // The resident share (NINFER_PEER_PREFILL_RESIDENT): some resident experts, and all of them.
    for (const int columns : {64, 4097}) {
        for (const int percent : {1, 50, 100}) {
            for (const Residency& r : {residencies[1], residencies[2], residencies[3]}) { run_case(columns, r, percent, rng); }
        }
    }
    refusals();
    std::puts("moe peer split: ok");
    return 0;
}
