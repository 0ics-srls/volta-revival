// The wide entry of libninfer_peer_experts.so (ninfer_peer_compute_wide, NINFER_PEER_PREFILL) of this build, opened
// with dlopen on device 0: each column's routing-weighted sum of its peer slots' experts against the host. Where the
// library computes a piece on the canonical kernels (every build but sm_70's, and sm_70's pieces narrower than 64
// columns) the sums equal, bit for bit, ops::moe_combine's FP32 fma chain over the CPU expert engine's outputs
// (which equal the GPU's). Where it takes sm_70's FP16 tensor-core kernels (expert_hmma_sm70.h) the sums are not the
// canonical bits: they must lie within the FP64 criterion of a weighted sum (offloaded_moe_fixtures.h: each entry
// within its A8 gap plus 2^-8 of its exact value, the criterion test_offloaded_moe_qwen4.cu holds that route to,
// and the sum's own BF16 rounding).
//
// Two layers of 64 random experts (Q8_0 + Q8_0, Swift's format, and Q6_K + Q6_K), a cache of 96 frames (the second
// layer's candidates evict some of the first's, and the first is asked again at the end), pieces of 512 columns:
// calls of 1, 63, 64, 512 and 1,300 columns (three pieces, the last of 276), top-8 of the layer's experts, the slots
// of the candidates (two experts in three) the peer's, the others -1. The callbacks' ends ascend to the call's
// columns, and every written end follows a ready end at least as large. Records are loaded lazily: on a fresh peer
// whose candidates have no host address (version 3) every routed expert is fetched once through the callback, and
// none that no column routes to. Calls with the whole routing first (version 5) are checked the same way, their
// routing callback called once before any column; on a fresh peer each routed record is loaded once and displaces
// none, piece by piece and with the routing first (the times' counts). Then the refusals: a version 1
// configuration (which must not read the fields it does not have) opens and serves the narrow entry but not the
// wide one; a budget below a layer's experts; a call that routes to an expert the peer does not hold; a top_k above
// the configuration's.
//
// Usage: ninfer_peer_wide_test <path of libninfer_peer_experts.so>

#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/peer_experts_abi.h"
#include "offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"
#include "ops/offloaded_sparse_moe/peer/peer_wide.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH              = kShape.hidden;
constexpr int kExperts        = 64;
constexpr int kTopK           = 8;
constexpr int kPiece          = 512;
constexpr int kCacheFrames    = 96; // fewer than the two layers' 128 experts
constexpr int kMaxColumns     = 1300;

void cuda_ok(cudaError_t e, const char* what) {
    check(e == cudaSuccess, std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

// Pinned host memory for every context; `mapped` also gives it a device address (the narrow entry's x and y).
struct Pinned {
    void* p = nullptr;
    Pinned(std::size_t bytes, bool mapped) {
        cuda_ok(cudaHostAlloc(&p, bytes, cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0U)), "cudaHostAlloc");
        std::memset(p, 0, bytes);
    }
    ~Pinned() { cudaFreeHost(p); }
    Pinned(const Pinned&)            = delete;
    Pinned& operator=(const Pinned&) = delete;
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

struct Library {
    void* handle = nullptr;
    int (*open)(const NinferPeerConfig*, NinferPeer**)          = nullptr;
    int (*compute)(NinferPeer*, const NinferPeerCall*)          = nullptr;
    int (*compute_wide)(NinferPeer*, const NinferPeerWideCall*) = nullptr;
    int (*close)(NinferPeer*)                                   = nullptr;
    const char* (*error)(const NinferPeer*)                     = nullptr;

    explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        check(handle != nullptr, std::string("dlopen ") + path + ": " + (handle == nullptr ? dlerror() : ""));
        open         = reinterpret_cast<decltype(open)>(symbol("ninfer_peer_open"));
        compute      = reinterpret_cast<decltype(compute)>(symbol("ninfer_peer_compute"));
        compute_wide = reinterpret_cast<decltype(compute_wide)>(symbol("ninfer_peer_compute_wide"));
        close        = reinterpret_cast<decltype(close)>(symbol("ninfer_peer_close"));
        error        = reinterpret_cast<decltype(error)>(symbol("ninfer_peer_error"));
    }
    ~Library() { dlclose(handle); }
    Library(const Library&)            = delete;
    Library& operator=(const Library&) = delete;

private:
    void* symbol(const char* name) const {
        void* s = dlsym(handle, name);
        check(s != nullptr, std::string("the peer library does not export ") + name);
        return s;
    }
};

struct Layer {
    QType format                = QType::BF16;
    std::uint64_t stride        = 0;
    std::vector<std::vector<std::uint8_t>> records; // [kExperts]
    std::vector<const std::uint8_t*> addresses;     // [kExperts]
    std::map<int, DecodedRecord> decoded;           // the FP64 oracle's, as asked for

    const DecodedRecord& decode(int expert) {
        auto at = decoded.find(expert);
        if (at == decoded.end()) {
            at = decoded.emplace(expert, decode_record(format, records[static_cast<std::size_t>(expert)].data(), kShape)).first;
        }
        return at->second;
    }
};

// The callbacks' record: every end, and whether a written end ever passed the ready ends; with `layer`, fetch's
// source (the records the test holds) and the experts it fetched.
struct Ends {
    std::vector<std::int32_t> ready, written;
    bool written_early = false;
    const Layer* layer = nullptr;
    std::vector<std::int32_t> fetched;
    int routed = 0;           // on_routed's calls
    bool routed_late = false; // on_routed came after a ready()
};

int on_routed(void* context) {
    auto& e = *static_cast<Ends*>(context);
    ++e.routed;
    if (!e.ready.empty()) { e.routed_late = true; }
    return 0;
}

int on_fetch(void* context, std::int32_t expert, void* destination, std::uint64_t bytes) {
    auto& e = *static_cast<Ends*>(context);
    if (e.layer == nullptr || expert < 0 || expert >= kExperts) { return 1; }
    const auto& record = e.layer->records[static_cast<std::size_t>(expert)];
    if (bytes > record.size()) { return 1; }
    std::memcpy(destination, record.data(), bytes);
    e.fetched.push_back(expert);
    return 0;
}

int on_ready(void* context, std::int32_t end) {
    static_cast<Ends*>(context)->ready.push_back(end);
    return 0;
}

void on_written(void* context, std::int32_t end) {
    auto& e = *static_cast<Ends*>(context);
    if (e.ready.empty() || e.ready.back() < end) { e.written_early = true; }
    e.written.push_back(end);
}

bool ascends_to(const std::vector<std::int32_t>& ends, std::int32_t last) {
    return !ends.empty() && std::is_sorted(ends.begin(), ends.end()) &&
           std::adjacent_find(ends.begin(), ends.end()) == ends.end() && ends.back() == last;
}

struct Buffers {
    Pinned x{static_cast<std::size_t>(kH) * kMaxColumns * 2, false};
    Pinned ids{static_cast<std::size_t>(kTopK) * kMaxColumns * 4, false};
    Pinned weights{static_cast<std::size_t>(kTopK) * kMaxColumns * 4, false};
    Pinned y{static_cast<std::size_t>(kH) * kMaxColumns * 2, false};
};

// One wide call of `columns` columns on `layer` (index l), checked on a sample of its columns. With `fetch_all` every
// candidate's record address is null: the library fetches each one it must load through the callback (version 3).
// With `routing_first` the call gives its whole routing first (version 5): the callback is called once, before any ready(),
// and the records go up ahead of the pieces. The call's times count the records loaded and displaced (`times`).
// Returns the experts it fetched.
std::vector<std::int32_t> wide_call(const Library& library, NinferPeer* peer, Layer& layer, int l, int columns, Buffers& b,
                                    std::mt19937& rng, std::uint64_t& canonical_columns, std::uint64_t& tensor_columns,
                                    bool fetch_all = false, bool routing_first = false,
                                    NinferPeerWideTimes* times = nullptr) {
    const std::string where = std::string(format_name(layer.format)) + ", " + std::to_string(columns) + " columns" +
                              (fetch_all ? ", every record fetched" : "") + (routing_first ? ", the routing first" : "");
    std::vector<std::int32_t> candidates;
    for (int e = 0; e < kExperts; ++e) {
        if (e % 3 != 0) { candidates.push_back(e); }
    }
    std::vector<const std::uint8_t*> records;
    for (const std::int32_t e : candidates) {
        records.push_back(fetch_all ? nullptr : layer.addresses[static_cast<std::size_t>(e)]);
    }
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> share(0.05F, 1.0F);
    auto* xs = b.x.as<std::uint16_t>();
    auto* id = b.ids.as<std::int32_t>();
    auto* w  = b.weights.as<float>();
    for (std::size_t i = 0; i < static_cast<std::size_t>(columns) * kH; ++i) { xs[i] = bf16_bits(normal(rng)); }
    std::vector<int> order(kExperts);
    std::iota(order.begin(), order.end(), 0);
    for (int t = 0; t < columns; ++t) {
        std::shuffle(order.begin(), order.end(), rng);
        float total = 0.0F;
        for (int k = 0; k < kTopK; ++k) { total += (w[t * kTopK + k] = share(rng)); }
        for (int k = 0; k < kTopK; ++k) {
            w[t * kTopK + k] /= total;
            id[t * kTopK + k] = order[static_cast<std::size_t>(k)] % 3 != 0 ? order[static_cast<std::size_t>(k)] : -1;
        }
    }
    std::memset(b.y.p, 0xFF, static_cast<std::size_t>(columns) * kH * 2);
    Ends ends;
    ends.layer = &layer;
    NinferPeerWideCall call{};
    call.layer      = l;
    call.columns    = columns;
    call.top_k      = kTopK;
    call.candidates = static_cast<std::int32_t>(candidates.size());
    call.candidate  = candidates.data();
    call.record     = records.data();
    call.x          = xs;
    call.ids        = id;
    call.weights    = w;
    call.y          = b.y.as<std::uint16_t>();
    call.context    = &ends;
    call.ready      = &on_ready;
    call.written    = &on_written;
    call.fetch      = &on_fetch;
    call.times      = times;
    if (routing_first) { call.routed = &on_routed; }
    check(library.compute_wide(peer, &call) == 0, where + ": ninfer_peer_compute_wide: " + library.error(peer));
    check(ascends_to(ends.ready, columns) && ascends_to(ends.written, columns) && !ends.written_early,
          where + ": the callbacks' ends do not ascend to the call's columns, or a sum was announced before its columns");
    check(routing_first ? ends.routed == 1 && !ends.routed_late : ends.routed == 0,
          where + ": the routing callback was not called once before the columns");

    const auto* y = b.y.as<std::uint16_t>();
    std::vector<int> sample;
    for (int i = 0; i < std::min(columns, 10); ++i) { sample.push_back(i * columns / std::min(columns, 10)); }
    sample.push_back(columns - 1);
    const auto parts = om::record_geometry(layer.format, kShape);
    for (const int t : sample) {
        int piece_first = 0; // the library's piece holding column t (peer_wide::piece_end)
        while (om::peer_wide::piece_end(piece_first, columns, kPiece) <= t) {
            piece_first = om::peer_wide::piece_end(piece_first, columns, kPiece);
        }
        const int width = om::peer_wide::piece_end(piece_first, columns, kPiece) - piece_first;
        const bool tensor     = om::hmma::enabled() && width >= om::hmma::kMinColumns && om::hmma::serves(parts.gate_up, parts.down);
        const std::uint16_t* xt = xs + static_cast<std::size_t>(t) * kH;
        const std::span<const std::uint16_t> got(y + static_cast<std::size_t>(t) * kH, kH);
        if (tensor) {
            SumOracle oracle;
            for (int k = 0; k < kTopK; ++k) {
                const std::int32_t e = id[t * kTopK + k];
                if (e >= 0) { add_entry(oracle, w[t * kTopK + k], layer.decode(e), xt, kShape); }
            }
            if (oracle.want.empty()) { oracle.want.assign(kH, 0.0); }
            double distance = 0.0;
            const bool ok = within(oracle, got, &distance); // first: the message reads the distance it measured
            check(ok, where + ": column " + std::to_string(t) + " is outside the FP64 criterion (distance " +
                          std::to_string(distance) + ", bound " + std::to_string(oracle.bound) + ")");
            ++tensor_columns;
            continue;
        }
        // ops::moe_combine over the peer's outputs: the primary's slots add w * 0, the zero shared term 0 * 0.
        std::vector<float> sum(kH, 0.0F);
        std::vector<std::uint16_t> out(kH);
        for (int k = 0; k < kTopK; ++k) {
            const std::int32_t e = id[t * kTopK + k];
            if (e >= 0) {
                const std::uint16_t* in[1] = {xt};
                std::uint16_t* o[1]        = {out.data()};
                om::expert_forward_cpu(om::best_cpu_isa(), layer.format, kShape,
                                       layer.records[static_cast<std::size_t>(e)].data(), 1, in, o);
            }
            for (int h = 0; h < kH; ++h) {
                sum[static_cast<std::size_t>(h)] =
                    std::fma(w[t * kTopK + k], e >= 0 ? bf16_value(out[static_cast<std::size_t>(h)]) : 0.0F, sum[static_cast<std::size_t>(h)]);
            }
        }
        for (int h = 0; h < kH; ++h) {
            check(got[static_cast<std::size_t>(h)] == bf16_bits(std::fma(0.0F, 0.0F, sum[static_cast<std::size_t>(h)])),
                  where + ": column " + std::to_string(t) + " differs from the canonical sum");
        }
        ++canonical_columns;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(columns) * kH; ++i) {
        check(std::isfinite(bf16_value(y[i])), where + ": a sum is not finite (or was not written)");
    }
    // Only routed experts the peer did not hold were fetched, each once.
    std::vector<std::uint8_t> routed(kExperts, 0);
    for (int i = 0; i < columns * kTopK; ++i) {
        if (id[i] >= 0) { routed[static_cast<std::size_t>(id[i])] = 1; }
    }
    std::vector<std::int32_t> fetched = ends.fetched;
    std::sort(fetched.begin(), fetched.end());
    check(std::adjacent_find(fetched.begin(), fetched.end()) == fetched.end(), where + ": a record was fetched twice");
    for (const std::int32_t e : fetched) {
        check(routed[static_cast<std::size_t>(e)] != 0, where + ": a record no column routes to was fetched");
    }
    check(fetch_all || fetched.empty(), where + ": a record with a host address was fetched");
    return fetched;
}

NinferPeerConfig make_config(const std::vector<NinferPeerLayer>& layers, std::uint64_t frame_bytes) {
    NinferPeerConfig c{};
    c.abi_version  = NINFER_PEER_ABI_VERSION;
    c.device       = 0;
    c.hidden       = kShape.hidden;
    c.intermediate = kShape.intermediate;
    c.layers       = static_cast<std::int32_t>(layers.size());
    c.max_jobs     = 8;
    c.max_columns  = 8;
    c.layer        = layers.data();
    c.vram_bytes   = frame_bytes * kCacheFrames;
    c.wide_columns = kPiece;
    c.wide_top_k   = kTopK;
    return c;
}

void refusals(const Library& library, const NinferPeerConfig& config, std::uint64_t frame_bytes, Layer& layer,
              Buffers& b) {
    // A version 1 caller: the fields after vram_bytes are not its own, and nonsense there must not be read.
    {
        NinferPeerConfig v1 = config;
        v1.abi_version      = 1;
        v1.wide_columns     = -5;
        v1.wide_top_k       = 99;
        NinferPeer* peer    = nullptr;
        check(library.open(&v1, &peer) == 0 && peer != nullptr,
              std::string("a version 1 configuration was refused: ") + library.error(nullptr));
        const Pinned x(static_cast<std::size_t>(kH) * 8 * 2, true), y(static_cast<std::size_t>(kH) * 8 * 2, true);
        const std::int32_t expert = 1, ncols = 1;
        const std::int32_t column[1][NINFER_PEER_JOB_COLUMNS] = {{0}};
        const std::uint8_t* record = layer.addresses[1];
        NinferPeerCall narrow{};
        narrow.layer  = 0;
        narrow.jobs   = 1;
        narrow.expert = &expert;
        narrow.ncols  = &ncols;
        narrow.column = column;
        narrow.record = &record;
        narrow.x      = x.as<std::uint16_t>();
        narrow.y      = y.as<std::uint16_t>();
        check(library.compute(peer, &narrow) == 0, std::string("a version 1 peer's narrow call: ") + library.error(peer));
        NinferPeerWideCall wide{};
        wide.layer   = 0;
        wide.columns = 1;
        wide.top_k   = 1;
        wide.x       = b.x.as<std::uint16_t>();
        wide.ids     = b.ids.as<std::int32_t>();
        wide.weights = b.weights.as<float>();
        wide.y       = b.y.as<std::uint16_t>();
        check(library.compute_wide(peer, &wide) != 0 && std::strstr(library.error(peer), "without the wide entry") != nullptr,
              "a version 1 peer accepted a wide call");
        check(library.close(peer) == 0, "ninfer_peer_close");
    }
    // A budget below a layer's experts.
    {
        NinferPeerConfig small = config;
        small.vram_bytes       = frame_bytes * (kExperts - 1);
        NinferPeer* peer       = nullptr;
        check(library.open(&small, &peer) != 0 && peer == nullptr &&
                  std::strstr(library.error(nullptr), "every expert of a layer") != nullptr,
              "a budget below a layer's experts was accepted with the wide entry");
    }
    // A routed expert the peer does not hold, then a top_k above the configuration's: each on a fresh peer (a refused
    // call fails the peer).
    for (const int variant : {0, 1}) {
        NinferPeer* peer = nullptr;
        check(library.open(&config, &peer) == 0, std::string("ninfer_peer_open: ") + library.error(nullptr));
        const std::int32_t candidate = 1;
        const std::uint8_t* record   = layer.addresses[1];
        auto* id                     = b.ids.as<std::int32_t>();
        auto* w                      = b.weights.as<float>();
        for (int k = 0; k < kTopK; ++k) {
            id[k] = k == 0 ? 1 : (k == 1 ? 5 : -1);
            w[k]  = 1.0F / kTopK;
        }
        NinferPeerWideCall wide{};
        wide.layer      = 0;
        wide.columns    = 1;
        wide.top_k      = variant == 0 ? kTopK : kTopK + 1;
        wide.candidates = 1;
        wide.candidate  = &candidate;
        wide.record     = &record;
        wide.x          = b.x.as<std::uint16_t>();
        wide.ids        = id;
        wide.weights    = w;
        wide.y          = b.y.as<std::uint16_t>();
        const char* want = variant == 0 ? "does not hold" : "top_k is out of range";
        check(library.compute_wide(peer, &wide) != 0 && std::strstr(library.error(peer), want) != nullptr,
              std::string("a wide call was accepted: ") + want);
        check(library.close(peer) == 0, "ninfer_peer_close");
    }
    std::puts("refusals: ok");
}

} // namespace

int main(int argc, char** argv) {
    check(argc >= 2, "usage: ninfer_peer_wide_test <path of libninfer_peer_experts.so>");
    int devices = 0;
    check(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "no usable CUDA device");
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    std::mt19937 rng(4090);

    std::vector<Layer> layers(2);
    std::vector<NinferPeerLayer> peer_layers;
    std::uint64_t frame_bytes = 0;
    const QType formats[] = {QType::GGML_REC_Q8_0_Q8_0, QType::GGML_REC_Q6_K_Q6_K};
    for (std::size_t l = 0; l < layers.size(); ++l) {
        Layer& layer = layers[l];
        layer.format = formats[l];
        layer.stride = (om::record_geometry(layer.format, kShape).bytes + 255) / 256 * 256;
        for (int e = 0; e < kExperts; ++e) { layer.records.push_back(random_record(layer.format, rng, kShape)); }
        for (const auto& r : layer.records) { layer.addresses.push_back(r.data()); }
        peer_layers.push_back({.record_stride = layer.stride, .format = static_cast<std::uint32_t>(layer.format), .experts = kExperts});
        frame_bytes = std::max(frame_bytes, (om::record_geometry(layer.format, kShape).bytes + 15) / 16 * 16);
    }
    const Library library(argv[1]);
    const NinferPeerConfig config = make_config(peer_layers, frame_bytes);
    NinferPeer* peer              = nullptr;
    check(library.open(&config, &peer) == 0 && peer != nullptr, std::string("ninfer_peer_open: ") + library.error(nullptr));

    Buffers buffers;
    std::uint64_t canonical = 0, tensor = 0;
    for (const int l : {0, 1, 0}) {
        for (const int columns : {1, 63, 64, 512, kMaxColumns}) {
            wide_call(library, peer, layers[static_cast<std::size_t>(l)], l, columns, buffers, rng, canonical, tensor);
        }
        std::printf("%s: wide calls of 1 to %d columns ok\n", format_name(layers[static_cast<std::size_t>(l)].format),
                    kMaxColumns);
    }
    // The same with the whole routing first (version 5): the records go up on their own stream ahead of the pieces,
    // the layers still taking each other's frames.
    for (const int l : {1, 0, 1}) {
        for (const int columns : {1, 64, kMaxColumns}) {
            wide_call(library, peer, layers[static_cast<std::size_t>(l)], l, columns, buffers, rng, canonical, tensor,
                      false, true);
        }
    }
    std::puts("the routing first: wide calls ok");
    check(library.close(peer) == 0, std::string("ninfer_peer_close: ") + library.error(nullptr));
    // The counts (version 5): on a fresh peer the first call loads each routed record once, displacing none (the cache
    // holds more than a layer); the same call again loads nothing.
    for (const bool routed : {false, true}) {
        NinferPeer* fresh = nullptr;
        check(library.open(&config, &fresh) == 0, std::string("ninfer_peer_open: ") + library.error(nullptr));
        NinferPeerWideTimes first{}, second{};
        const auto fetched = wide_call(library, fresh, layers[1], 1, kMaxColumns, buffers, rng, canonical, tensor, true,
                                       routed, &first);
        const std::string label = routed ? "the routing first" : "piece by piece";
        check(first.loaded == fetched.size() && first.evicted == 0,
              label + ": a fresh peer's call did not load each routed record once, displacing none");
        // A second call on the same layer routes again: what it loads are the experts the first did not route to.
        const auto again = wide_call(library, fresh, layers[1], 1, kMaxColumns, buffers, rng, canonical, tensor, true,
                                     routed, &second);
        check(second.loaded == again.size() && second.evicted == 0,
              label + ": the second call's loads are not the records it fetched");
        std::printf("%s: %llu records loaded on a fresh peer, %llu by the second call\n", label.c_str(),
                    static_cast<unsigned long long>(first.loaded), static_cast<unsigned long long>(second.loaded));
        check(library.close(fresh) == 0, std::string("ninfer_peer_close: ") + library.error(nullptr));
    }
    // Records with no host copy (version 3): a fresh peer fetches every routed expert, once, through the callback.
    {
        NinferPeer* fresh = nullptr;
        check(library.open(&config, &fresh) == 0, std::string("ninfer_peer_open: ") + library.error(nullptr));
        const auto fetched = wide_call(library, fresh, layers[0], 0, kMaxColumns, buffers, rng, canonical, tensor, true);
        const auto again   = wide_call(library, fresh, layers[0], 0, kMaxColumns, buffers, rng, canonical, tensor, true);
        std::printf("fetch: %zu records on the first call, %zu on the second (the peer held the rest)\n", fetched.size(),
                    again.size());
        check(!fetched.empty(), "no record was fetched");
        check(library.close(fresh) == 0, std::string("ninfer_peer_close: ") + library.error(nullptr));
    }
    std::printf("sampled columns: %llu bit for bit against the canonical sum, %llu within the FP64 criterion "
                "(tensor-core pieces)\n",
                static_cast<unsigned long long>(canonical), static_cast<unsigned long long>(tensor));
    check(canonical > 0, "no column was checked against the canonical sum");
    refusals(library, config, frame_bytes, layers[0], buffers);
    std::puts("peer wide: ok");
    return 0;
}
