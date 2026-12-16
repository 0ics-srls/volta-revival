// Two GPUs (NINFER_PEER_PREFILL): a wide layer call split between the primary (device 0) and the peer (device 1, the
// other architecture's libninfer_peer_experts.so named by NINFER_TEST_PEER_LIBRARY, which the component's `prove`
// action sets), in the order execution::Forward::moe runs it: moe_route, moe_peer_split, PeerMissService::wide_submit,
// moe_dispatch and moe_experts_narrow over the primary's resident experts, wide_join, moe_peer_place, moe_combine.
// Against the same call with every expert on the primary:
//   - every expert resident: the same y bit for bit, and nothing handed to the peer;
//   - one expert in three resident, and none: on a sample of columns both y within the FP64 criterion of the
//     weighted sum (offloaded_moe_fixtures.h: each expert within its A8 gap plus 2^-8 of its exact value, as
//     test_offloaded_moe_qwen4.cu holds sm_70's FP16 tensor-core route, which either card may take here; the peer's
//     experts arrive summed and rounded to BF16, the sum's rounding beside), and the peer handed exactly the packed
//     columns.
// Calls of 100 and 16,384 columns (a wide prefill call's width; the peer's pieces 3,000 wide, which do not divide
// it) over two layers of 256 random experts (Qwen4-35B-A3B's; Q8_0 + Q8_0, Swift's format, and Q6_K + Q6_K); then a
// call given up after its submission (wide_abandon), whose exchange must be left as the split wrote it, followed by
// one that must come out right. The exchange is VMM memory mapped for the primary alone, as the Engine's lent arena
// (the expert frame pool, a VmmArena) is: the copies into it must be made with the primary current.
//
// With one expert in three resident, the resident share (NINFER_PEER_PREFILL_RESIDENT) at 0, 50 and 100 percent: the
// resident experts have no RAM copy (their slots are null, as for the experts the primary's VRAM holds alone), so the
// service fetches those the peer must load from the primary's frames; the peer's cache holds 300 records, fewer than
// the two layers' 512, so the layers take each other's frames and records are loaded again call after call. Every
// call's WideStats are checked against the call: its columns, the pairs of the peer's experts and of them the resident
// ones (the fixtures' handed_residents states the share), the bytes, no idle time after wide_mark. The 16,384-column
// calls print their counters and times (figures, not checks). With one GPU or without NINFER_TEST_PEER_LIBRARY it has
// nothing to test and ends as skipped (77).

#include "core/arena.h"
#include "core/tensor.h"
#include "core/vmm_arena.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "offloaded_moe_fixtures.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH = kShape.hidden, kExperts = 256, kTopK = 8;
constexpr int kWideColumns = 16384, kPiece = 3000;
static_assert(kWideColumns % kPiece != 0, "the last piece must be a partial one");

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

// A layer's records: the pinned host bank (mapped, the primary's host_records and the peer's source) and a device
// copy of every record (the primary's frames, frame e at e).
struct Bank {
    QType format         = QType::BF16;
    std::uint64_t stride = 0;
    std::vector<std::vector<std::uint8_t>> records;
    std::uint8_t* host   = nullptr;
    std::uint8_t* mapped = nullptr;
    DeviceBuffer frames;
    std::map<int, DecodedRecord> decoded;
    // The service's slot table (PeerMissService::Layer::slots): each expert's RAM copy, or null for one the primary's
    // VRAM holds alone.
    std::vector<const std::uint8_t*> slots;

    // Whether expert e has a RAM copy, published as the residency publishes it (a release store).
    void publish(int e, bool in_ram) {
        std::atomic_ref<const std::uint8_t*>(slots[static_cast<std::size_t>(e)])
            .store(in_ram ? host + stride * static_cast<std::size_t>(e) : nullptr, std::memory_order_release);
    }

    Bank(QType f, std::mt19937& rng) : format(f), stride((om::record_geometry(f, kShape).bytes + 255) / 256 * 256) {
        cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * kExperts, cudaHostAllocMapped | cudaHostAllocPortable),
                "cudaHostAlloc");
        cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), host, 0), "cudaHostGetDevicePointer");
        std::memset(host, 0, stride * kExperts);
        for (int e = 0; e < kExperts; ++e) {
            records.push_back(random_record(format, rng, kShape));
            std::memcpy(host + stride * static_cast<std::size_t>(e), records.back().data(), records.back().size());
        }
        frames = DeviceBuffer(stride * kExperts);
        frames.copy_from_host(host, stride * kExperts);
        slots.resize(kExperts);
        for (int e = 0; e < kExperts; ++e) { publish(e, true); }
    }
    ~Bank() { cudaFreeHost(host); }
    Bank(const Bank&)            = delete;
    Bank& operator=(const Bank&) = delete;

    const DecodedRecord& decode(int expert) {
        auto at = decoded.find(expert);
        if (at == decoded.end()) {
            at = decoded.emplace(expert, decode_record(format, records[static_cast<std::size_t>(expert)].data(), kShape)).first;
        }
        return at->second;
    }
};

// One call's inputs on the primary: x, the routing, the shared term.
struct Call {
    int columns = 0;
    DeviceBuffer x, ids, weights, gate, shared;
    std::vector<std::uint16_t> host_x, host_shared;
    std::vector<std::int32_t> host_ids;
    std::vector<float> host_weights, host_gate;

    Call(int t, std::mt19937& rng)
        : columns(t), x(static_cast<std::size_t>(kH) * t * 2), ids(static_cast<std::size_t>(kTopK) * t * 4),
          weights(static_cast<std::size_t>(kTopK) * t * 4), gate(static_cast<std::size_t>(t) * 4),
          shared(static_cast<std::size_t>(kH) * t * 2) {
        std::normal_distribution<float> normal(0.0F, 1.0F), wide(0.0F, 2.0F), small(0.0F, 0.1F);
        host_x.resize(static_cast<std::size_t>(kH) * t);
        for (auto& v : host_x) { v = bf16_bits(normal(rng)); }
        host_shared.resize(host_x.size());
        for (auto& v : host_shared) { v = bf16_bits(small(rng)); }
        upload(x.p, host_x);
        upload(shared.p, host_shared);
        std::vector<float> logits(static_cast<std::size_t>(kExperts + 1) * t);
        for (auto& v : logits) { v = wide(rng); }
        DeviceBuffer d_logits(logits.size() * 4);
        upload(d_logits.p, logits);
        ops::MoeRouting r = routing();
        ops::moe_route(Tensor(d_logits.p, DType::FP32, {kExperts + 1, t}), kTopK, r, nullptr);
        cuda_ok(cudaDeviceSynchronize(), "route");
        host_ids     = download<std::int32_t>(ids.p, static_cast<std::size_t>(kTopK) * t);
        host_weights = download<float>(weights.p, static_cast<std::size_t>(kTopK) * t);
        // The shared expert's gate is the route's too (the sigmoid of the last logit row).
        host_gate = download<float>(gate.p, static_cast<std::size_t>(t));
    }

    ops::MoeRouting routing() const {
        return {Tensor(ids.p, DType::I32, {kTopK, columns}), Tensor(weights.p, DType::FP32, {kTopK, columns}),
                Tensor(gate.p, DType::FP32, {columns})};
    }
    // The routing as routed (a split rewrites it).
    void restore_routing() const {
        upload(ids.p, host_ids);
        upload(weights.p, host_weights);
    }
};

// The primary's half of a layer call: dispatch over `routing`, its experts from the frames `frames` marks resident.
struct Primary {
    DeviceBuffer frames, dispatch, workspace, outputs, y;
    explicit Primary(const Call& c)
        : frames(kExperts * 4), dispatch(ops::moe_dispatch_bytes(kExperts, kTopK * c.columns)),
          workspace(ops::moe_experts_narrow_workspace_bytes(kShape, std::min(kExperts, kTopK * c.columns),
                                                            kTopK * c.columns, c.columns, false)),
          outputs(static_cast<std::size_t>(kH) * kTopK * c.columns * 2), y(static_cast<std::size_t>(kH) * c.columns * 2) {}

    void experts(const Bank& bank, const Call& c, ops::MoeRouting& routing, cudaStream_t s) {
        ops::MoeDispatch d = ops::carve_moe_dispatch(dispatch.p, kExperts, kTopK * c.columns);
        ops::moe_dispatch(routing, kExperts, d, nullptr, s);
        ops::MoeExpertSource source;
        source.format        = bank.format;
        source.frame_base    = static_cast<const std::uint8_t*>(bank.frames.p);
        source.frames        = static_cast<const std::int32_t*>(frames.p);
        source.host_records  = bank.mapped;
        source.record_stride = bank.stride;
        Tensor out           = outputs_tensor(c);
        ops::moe_experts_narrow(kShape, Tensor(c.x.p, DType::BF16, {kH, c.columns}), d, source, kTopK,
                                std::min(kExperts, kTopK * c.columns), workspace.p, out, s);
    }
    Tensor outputs_tensor(const Call& c) const { return Tensor(outputs.p, DType::BF16, {kH, kTopK * c.columns}); }
    void combine(const Call& c, const ops::MoeRouting& routing, cudaStream_t s) {
        Tensor out = Tensor(y.p, DType::BF16, {kH, c.columns});
        ops::moe_combine(outputs_tensor(c), routing, Tensor(c.shared.p, DType::BF16, {kH, c.columns}), out, s);
    }
};

// The reference: every expert on the primary.
std::vector<std::uint16_t> all_on_primary(const Bank& bank, const Call& c, cudaStream_t s) {
    c.restore_routing();
    Primary p(c);
    std::vector<std::int32_t> frames(kExperts);
    for (int e = 0; e < kExperts; ++e) { frames[static_cast<std::size_t>(e)] = e; }
    upload(p.frames.p, frames);
    ops::MoeRouting routing = c.routing();
    p.experts(bank, c, routing, s);
    p.combine(c, routing, s);
    cuda_ok(cudaStreamSynchronize(s), "the reference call");
    return download<std::uint16_t>(p.y.p, static_cast<std::size_t>(kH) * c.columns);
}

// The split's arrays, and the exchange in VMM memory of the primary (device 0) only, like the lent arena's.
struct Split {
    struct Exchange {
        VmmArena arena;
        void* p = nullptr;
        explicit Exchange(std::size_t bytes) : arena(0, bytes, kVmmChunk) {
            while (arena.mapped_bytes() < bytes) { check(arena.map_chunk(), "mapping the exchange's VMM chunks"); }
            p = arena.base();
        }
    };
    static constexpr std::size_t kVmmChunk = 64ULL << 20; // ExpertResidency::kChunkBytes
    DeviceBuffer bytes;
    Exchange exchange;
    ops::MoePeerSplit view;
    explicit Split(int columns)
        : bytes(ops::moe_peer_split_bytes(kTopK, columns)), exchange(static_cast<std::size_t>(kH) * columns * 2),
          view(ops::carve_moe_peer_split(bytes.p, kTopK, columns)) {}
};

struct PeerRun {
    std::vector<std::uint16_t> y;
    std::int32_t packed = 0;
    double leg_ms       = 0.0;
    om::PeerMissService::WideStats stats; // this call's
};

// The call with the peer: the experts `resident` marks stay on the primary, the others are the peer's, and with
// `resident_percent` that share of the resident pairs too (moe_peer_split). A resident expert has no RAM copy here
// (its slot is null, as for an expert the primary's VRAM holds alone): when the peer needs it, the service fetches
// it from the primary's frame.
PeerRun with_peer(om::PeerMissService& service, int layer, Bank& bank, const Call& c,
                  const std::vector<std::uint8_t>& resident, cudaStream_t s, int resident_percent = 0) {
    c.restore_routing();
    Primary p(c);
    std::vector<std::int32_t> frames(kExperts, -1), candidates;
    for (int e = 0; e < kExperts; ++e) {
        const bool here = resident[static_cast<std::size_t>(e)] != 0;
        if (here) { frames[static_cast<std::size_t>(e)] = e; }
        if (!here || resident_percent > 0) { candidates.push_back(e); }
        bank.publish(e, !here);
    }
    upload(p.frames.p, frames);
    Split split(c.columns);
    ops::MoeRouting routing = c.routing();
    Tensor exchange(split.exchange.p, DType::BF16, {kH, c.columns});
    const std::uint64_t before = service.served_wide_columns();
    const auto stats_before    = service.wide_stats();
    service.wide_mark();
    const auto start = std::chrono::steady_clock::now();
    ops::moe_peer_split(Tensor(c.x.p, DType::BF16, {kH, c.columns}), routing, static_cast<const std::int32_t*>(p.frames.p),
                        kExperts, split.view, exchange, s, resident_percent);
    service.wide_submit({.layer        = layer,
                         .top_k        = kTopK,
                         .split        = split.view,
                         .exchange     = exchange,
                         .candidates   = candidates,
                         .frames       = frames,
                         .frame_base   = static_cast<const std::uint8_t*>(bank.frames.p),
                         .frame_stride = bank.stride},
                        s);
    p.experts(bank, c, routing, s);
    service.wide_join(s);
    const auto joined = std::chrono::steady_clock::now();
    Tensor outputs    = p.outputs_tensor(c);
    ops::moe_peer_place(split.view, exchange, kTopK, outputs, s);
    p.combine(c, routing, s);
    cuda_ok(cudaStreamSynchronize(s), "the call with the peer");
    PeerRun out;
    out.y      = download<std::uint16_t>(p.y.p, static_cast<std::size_t>(kH) * c.columns);
    out.packed = download<std::int32_t>(split.view.count, 1)[0];
    out.leg_ms = std::chrono::duration<double, std::milli>(joined - start).count();
    check(service.served_wide_columns() - before == static_cast<std::uint64_t>(out.packed),
          "the peer was not handed exactly the packed columns");
    const auto after = service.wide_stats();
    using Stats      = om::PeerMissService::WideStats;
    for (std::uint64_t Stats::*field :
         {&Stats::calls, &Stats::columns, &Stats::pairs, &Stats::resident_pairs, &Stats::fetched, &Stats::bytes_out,
          &Stats::bytes_back, &Stats::join_wait_ns, &Stats::primary_idle_ns, &Stats::split_wait_ns, &Stats::busy_ns,
          &Stats::idle_ns, &Stats::out_ns, &Stats::back_ns, &Stats::upload_ns, &Stats::load_ns, &Stats::dispatch_ns,
          &Stats::experts_ns, &Stats::combine_ns, &Stats::download_ns, &Stats::span_ns}) {
        out.stats.*field = after.*field - stats_before.*field;
    }
    // The counters against the call: its columns and bytes, the pairs of the peer's experts (the non-resident ones
    // and the resident share, which the fixtures' oracle states), no idle time after wide_mark.
    const auto hand = handed_residents(c.host_ids, frames, resident_percent);
    std::uint64_t pairs = 0, resident_pairs = 0;
    for (const std::int32_t id : c.host_ids) {
        const bool here = frames[static_cast<std::size_t>(id)] >= 0;
        if (!here || hand[static_cast<std::size_t>(id)] != 0) { ++pairs; }
        if (here && hand[static_cast<std::size_t>(id)] != 0) { ++resident_pairs; }
    }
    const auto n = static_cast<std::uint64_t>(out.packed);
    check(out.stats.calls == 1 && out.stats.columns == n && out.stats.pairs == pairs &&
              out.stats.resident_pairs == resident_pairs && out.stats.bytes_out == n * (kH * 2 + kTopK * 8) &&
              out.stats.bytes_back == n * kH * 2 && out.stats.idle_ns == 0 && out.stats.busy_ns > 0 &&
              out.stats.join_wait_ns > 0,
          "the wide entry's counters disagree with the call");
    // With columns, every timed stage ran: the copies out and back, and the peer's upload, experts and download.
    check(n == 0 || (out.stats.out_ns > 0 && out.stats.back_ns > 0 && out.stats.upload_ns > 0 &&
                     out.stats.experts_ns > 0 && out.stats.download_ns > 0 && out.stats.span_ns > 0),
          "a stage of the wide call was not timed");
    return out;
}

// The weighted sum of column t's experts plus its shared term, against FP64.
SumOracle oracle_of(Bank& bank, const Call& c, int t) {
    SumOracle o;
    const std::uint16_t* x = c.host_x.data() + static_cast<std::size_t>(t) * kH;
    for (int k = 0; k < kTopK; ++k) {
        const std::size_t e = static_cast<std::size_t>(t) * kTopK + static_cast<std::size_t>(k);
        add_entry(o, c.host_weights[e], bank.decode(c.host_ids[e]), x, kShape);
    }
    for (int h = 0; h < kH; ++h) {
        o.want[static_cast<std::size_t>(h)] += static_cast<double>(c.host_gate[static_cast<std::size_t>(t)]) *
                                               bf16_value(c.host_shared[static_cast<std::size_t>(t) * kH + static_cast<std::size_t>(h)]);
    }
    return o;
}

void check_sample(Bank& bank, const Call& c, const std::vector<std::uint16_t>& y, const std::vector<std::uint16_t>& ref,
                  const std::string& where) {
    for (int i = 0; i < 8; ++i) {
        const int t          = i * (c.columns - 1) / 7;
        const SumOracle o    = oracle_of(bank, c, t);
        const std::size_t at = static_cast<std::size_t>(t) * kH;
        double got = 0.0, want = 0.0;
        // Each verdict first: the message reads the distance it measured.
        const bool ref_ok = within(o, std::span<const std::uint16_t>(ref).subspan(at, kH), &want);
        check(ref_ok, where + ": the reference's column " + std::to_string(t) + " is outside the FP64 criterion (distance " +
                          std::to_string(want) + ")");
        const bool ok = within(o, std::span<const std::uint16_t>(y).subspan(at, kH), &got);
        check(ok, where + ": column " + std::to_string(t) + " with the peer is outside the FP64 criterion (distance " +
                      std::to_string(got) + ", bound " + std::to_string(o.bound + 0x1p-8 * norm2(o.want)) + ")");
    }
    for (const std::uint16_t v : y) { check(std::isfinite(bf16_value(v)), where + ": an output is not finite"); }
    double d2 = 0.0, r2 = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double a = bf16_value(y[i]), b = bf16_value(ref[i]);
        d2 += (a - b) * (a - b);
        r2 += b * b;
    }
    std::printf("%s: y with the peer against all on the primary, normwise %.2e\n", where.c_str(), std::sqrt(d2 / r2));
}

int run(const char* library) {
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp primary{}, peer{};
    cuda_ok(cudaGetDeviceProperties(&primary, 0), "cudaGetDeviceProperties");
    cuda_ok(cudaGetDeviceProperties(&peer, 1), "cudaGetDeviceProperties");
    std::printf("primary %s, peer %s (%s)\n", primary.name, peer.name, library);
    std::mt19937 rng(36);
    std::vector<std::unique_ptr<Bank>> banks;
    banks.push_back(std::make_unique<Bank>(QType::GGML_REC_Q8_0_Q8_0, rng));
    banks.push_back(std::make_unique<Bank>(QType::GGML_REC_Q6_K_Q6_K, rng));
    std::vector<om::PeerMissService::Layer> layers;
    std::uint64_t frame_bytes = 0;
    for (const auto& b : banks) {
        layers.push_back({nullptr, b->stride, b->format, b->slots.data()});
        frame_bytes = std::max(frame_bytes, (om::record_geometry(b->format, kShape).bytes + 15) / 16 * 16);
    }
    om::PeerMissService::Options options;
    options.device       = "1";
    options.library      = library;
    // Fewer frames than the two layers' 512 experts (a layer's 256 and a few): the layers take each other's frames,
    // so the peer reloads records (from RAM, or fetched from the primary) call after call, as a cache that cannot
    // hold every record does.
    options.vram_bytes   = frame_bytes * 300;
    options.max_jobs     = 64;
    options.max_columns  = 64;
    options.experts      = kExperts;
    options.shape        = kShape;
    options.wide_columns = kWideColumns;
    options.wide_piece   = kPiece;
    options.top_k        = kTopK;
    om::PeerMissService service(layers, options);
    cudaStream_t s = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");

    for (std::size_t l = 0; l < banks.size(); ++l) {
        Bank& bank = *banks[l];
        for (const int columns : {100, kWideColumns}) {
            const Call c(columns, rng);
            const auto ref = all_on_primary(bank, c, s);
            const std::string name = std::string(format_name(bank.format)) + ", T=" + std::to_string(columns);
            std::vector<std::uint8_t> resident(kExperts, 1);
            const PeerRun all = with_peer(service, static_cast<int>(l), bank, c, resident, s);
            check(all.packed == 0 && all.y == ref, name + ", every expert resident: not the reference's y bit for bit");
            for (const int every : {3, 0}) {
                for (int e = 0; e < kExperts; ++e) { resident[static_cast<std::size_t>(e)] = every > 0 && e % every == 0; }
                // With residents, their share too: none, half, all (the primary then computes no routed expert).
                for (const int percent : every > 0 ? std::vector<int>{0, 50, 100} : std::vector<int>{0}) {
                    const PeerRun got       = with_peer(service, static_cast<int>(l), bank, c, resident, s, percent);
                    const std::string where = name + (every > 0 ? ", one in three resident" : ", none resident") + ", " +
                                              std::to_string(percent) + "% of the resident pairs handed";
                    check(got.packed > 0, where + ": the peer was handed nothing");
                    check(percent == 0 || got.stats.resident_pairs > 0, where + ": no resident pair was handed");
                    check_sample(bank, c, got.y, ref, where);
                    if (columns == kWideColumns) {
                        const auto& w = got.stats;
                        const auto ms = [](std::uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
                        std::printf("%s: %llu columns, %llu pairs (%llu resident), %llu records fetched; submit to join "
                                    "%.1f ms, primary idle %.1f ms, split wait %.1f ms, peer leg %.1f ms (out %.1f, back "
                                    "%.1f; upload %.1f, load %.1f, dispatch %.1f, experts %.1f, combine %.1f, download "
                                    "%.1f, span %.1f)\n",
                                    where.c_str(), static_cast<unsigned long long>(w.columns),
                                    static_cast<unsigned long long>(w.pairs), static_cast<unsigned long long>(w.resident_pairs),
                                    static_cast<unsigned long long>(w.fetched), got.leg_ms, ms(w.primary_idle_ns),
                                    ms(w.split_wait_ns), ms(w.busy_ns), ms(w.out_ns), ms(w.back_ns), ms(w.upload_ns),
                                    ms(w.load_ns), ms(w.dispatch_ns), ms(w.experts_ns), ms(w.combine_ns), ms(w.download_ns),
                                    ms(w.span_ns));
                    }
                }
            }
        }
        if (l + 1 < banks.size()) { bank.decoded.clear(); } // the FP64 oracle's decoded records: GiBs at 256 experts
    }

    // A call given up after its submission: its exchange stays as the split wrote it; the next call is right.
    {
        Bank& bank = *banks[0];
        for (int e = 0; e < kExperts; ++e) { bank.publish(e, true); }
        const Call c(kPiece + 7, rng);
        c.restore_routing();
        Primary p(c);
        upload(p.frames.p, std::vector<std::int32_t>(kExperts, -1));
        Split split(c.columns);
        ops::MoeRouting routing = c.routing();
        Tensor exchange(split.exchange.p, DType::BF16, {kH, c.columns});
        ops::moe_peer_split(Tensor(c.x.p, DType::BF16, {kH, c.columns}), routing,
                            static_cast<const std::int32_t*>(p.frames.p), kExperts, split.view, exchange, s);
        cuda_ok(cudaStreamSynchronize(s), "split");
        const auto packed = download<std::uint16_t>(split.exchange.p, static_cast<std::size_t>(kH) * c.columns);
        std::vector<std::int32_t> all(kExperts);
        for (int e = 0; e < kExperts; ++e) { all[static_cast<std::size_t>(e)] = e; }
        service.wide_submit({.layer = 0, .top_k = kTopK, .split = split.view, .exchange = exchange, .candidates = all}, s);
        service.wide_abandon();
        const Call next(200, rng);
        const auto ref    = all_on_primary(bank, next, s);
        const PeerRun got = with_peer(service, 0, bank, next, std::vector<std::uint8_t>(kExperts, 0), s);
        check_sample(bank, next, got.y, ref, "after an abandoned call");
        check(download<std::uint16_t>(split.exchange.p, packed.size()) == packed,
              "the service copied sums into an abandoned call's exchange");
        check(service.failure().empty(), "the service failed: " + service.failure());
    }
    cuda_ok(cudaStreamDestroy(s), "cudaStreamDestroy");
    check(service.failure().empty(), "the service failed: " + service.failure());
    std::printf("peer prefill: %llu packed columns computed on the peer, ok\n",
                static_cast<unsigned long long>(service.served_wide_columns()));
    return 0;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("SKIP: the peer needs a second CUDA device; this process sees %d\n", devices);
        return 77;
    }
    const char* library = std::getenv("NINFER_TEST_PEER_LIBRARY");
    if (library == nullptr || *library == '\0') {
        std::puts("SKIP: NINFER_TEST_PEER_LIBRARY does not name the peer library (libninfer_peer_experts.so of the "
                  "other architecture's build)");
        return 77;
    }
    try {
        return run(library);
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
