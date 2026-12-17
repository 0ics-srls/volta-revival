// libninfer_peer_experts.so (include/ninfer/ops/peer_experts_abi.h) against offloaded_moe::CpuMissService: the same
// request, served by the CPU service through its mapped channel and by this build's peer library opened with dlopen
// and placed on device 0, must give the same y bit for bit.
//
// With NINFER_TEST_QWEN4EXP_ARTIFACT the records are the real ones of layers 0, 13 and 39 of the model (64 experts of
// each, every fourth); without it they are random records of three Qwen4-35B-A3B formats, so the test never skips.
// Requests of 1, 8 and 64 jobs with 1 and 8 columns a job, then one of mixed widths in which an expert takes several
// jobs. The peer's cache is smaller than the experts the test asks for, so records leave it and are read again.
// Last, with the primary's residency (ninfer_peer_primary) the records the primary holds leave the cache first.
//
// Usage: ninfer_peer_experts_test <path of libninfer_peer_experts.so>

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/peer_experts_abi.h"
#include "offloaded_moe_fixtures.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH              = kShape.hidden;
constexpr int kExperts        = 256;
constexpr int kLoaded         = 64; // experts of a layer the test holds: every fourth
constexpr int kMaxJobs        = 64;
constexpr int kMaxColumns     = 64;
constexpr int kCacheFrames    = 80; // fewer than the 3 * 64 experts asked for

void cuda_ok(cudaError_t e, const char* what) {
    check(e == cudaSuccess, std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}

struct Mapped {
    void* p = nullptr;
    explicit Mapped(std::size_t bytes) {
        cuda_ok(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
        std::memset(p, 0xFF, bytes);
    }
    ~Mapped() { cudaFreeHost(p); }
    Mapped(const Mapped&)            = delete;
    Mapped& operator=(const Mapped&) = delete;
};

struct Library {
    void* handle = nullptr;
    int (*open)(const NinferPeerConfig*, NinferPeer**)   = nullptr;
    int (*compute)(NinferPeer*, const NinferPeerCall*)   = nullptr;
    int (*records)(const NinferPeer*, std::uint64_t*, std::uint64_t*) = nullptr;
    int (*primary)(NinferPeer*, const std::int32_t*, std::int32_t)    = nullptr;
    int (*narrow_timing)(NinferPeer*, int, std::uint64_t*, std::uint64_t*) = nullptr;
    int (*close)(NinferPeer*)                            = nullptr;
    const char* (*error)(const NinferPeer*)              = nullptr;

    explicit Library(const char* path) : handle(dlopen(path, RTLD_NOW | RTLD_LOCAL)) {
        check(handle != nullptr, std::string("dlopen ") + path + ": " + (handle == nullptr ? dlerror() : ""));
        open    = reinterpret_cast<decltype(open)>(symbol("ninfer_peer_open"));
        compute = reinterpret_cast<decltype(compute)>(symbol("ninfer_peer_compute"));
        records = reinterpret_cast<decltype(records)>(symbol("ninfer_peer_records"));
        primary = reinterpret_cast<decltype(primary)>(symbol("ninfer_peer_primary"));
        narrow_timing = reinterpret_cast<decltype(narrow_timing)>(symbol("ninfer_peer_narrow_timing"));
        close   = reinterpret_cast<decltype(close)>(symbol("ninfer_peer_close"));
        error   = reinterpret_cast<decltype(error)>(symbol("ninfer_peer_error"));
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

// One layer's records as the engine holds them with partial RAM residency: a table of host addresses.
struct Layer {
    std::string name;
    QType format                = QType::BF16;
    std::uint64_t record_stride = 0;
    std::vector<std::vector<std::uint8_t>> records; // [kLoaded]
    std::vector<const std::uint8_t*> slots;         // [kExperts]: null for an expert the test does not hold

    void index() {
        slots.assign(kExperts, nullptr);
        for (int i = 0; i < kLoaded; ++i) { slots[static_cast<std::size_t>(i) * (kExperts / kLoaded)] = records[static_cast<std::size_t>(i)].data(); }
    }
};

std::vector<Layer> real_layers(const char* path) {
    artifact::Reader reader(path);
    std::vector<Layer> out;
    for (const int number : {0, 13, 39}) {
        Layer layer;
        layer.name        = "text/layers/" + std::to_string(number) + "/moe/experts";
        const auto bound = reader.directory().bindings.find(layer.name);
        check(bound != reader.directory().bindings.end() && bound->second.parts.size() == 1,
              layer.name + " is not bound to one object of the artifact");
        const auto handle = bound->second.parts.front().object;
        const auto* object = std::get_if<artifact::TensorObject>(&reader.directory().objects[handle.index]);
        check(object != nullptr, layer.name + " is not a tensor");
        const auto& g = reader.geometry(handle);
        check(is_ggml_record(g.format) && g.shape.size() == 3 && g.shape[0] == kExperts && g.shape[1] == kH &&
                  g.shape[2] == kShape.intermediate,
              layer.name + " is not a [256, 2048, 512] bank of GGML expert records");
        layer.format        = g.format;
        layer.record_stride = g.record_stride;
        for (int i = 0; i < kLoaded; ++i) {
            const auto expert = static_cast<std::uint64_t>(i) * (kExperts / kLoaded);
            const auto bytes  = reader.read_range(object->offset + expert * g.record_stride, g.record_bytes);
            layer.records.emplace_back(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                                       reinterpret_cast<const std::uint8_t*>(bytes.data()) + bytes.size());
        }
        out.push_back(std::move(layer));
    }
    return out;
}

std::vector<Layer> random_layers(std::mt19937& rng) {
    std::vector<Layer> out;
    for (const QType format : {QType::GGML_REC_Q6_K_Q6_K, QType::GGML_REC_Q8_0_Q8_0, QType::GGML_REC_IQ4_XS_Q4_K}) {
        Layer layer;
        layer.name          = std::string("random ") + format_name(format);
        layer.format        = format;
        layer.record_stride = (om::record_geometry(format, kShape).bytes + 255) / 256 * 256;
        for (int i = 0; i < kLoaded; ++i) { layer.records.push_back(random_record(format, rng, kShape)); }
        out.push_back(std::move(layer));
    }
    return out;
}

// The requests of one layer: jobs x columns as the header lists them.
struct Request {
    std::string name;
    std::vector<std::int32_t> expert, ncols;
    std::vector<std::array<std::int32_t, om::kMaxColumns>> column;
};

Request make_request(std::string name, int jobs, int columns, bool mixed, std::mt19937& rng) {
    Request r;
    r.name = std::move(name);
    std::vector<std::int32_t> loaded(kLoaded);
    for (int i = 0; i < kLoaded; ++i) { loaded[static_cast<std::size_t>(i)] = i * (kExperts / kLoaded); }
    std::shuffle(loaded.begin(), loaded.end(), rng);
    std::vector<std::int32_t> all_columns(kMaxColumns);
    std::iota(all_columns.begin(), all_columns.end(), 0);
    std::uniform_int_distribution<int> width(1, om::kMaxColumns), reuse(0, 7);
    for (int j = 0; j < jobs; ++j) {
        // Mixed: an expert takes the next job too once in a while, as a job wider than eight columns does.
        const bool again = mixed && j > 0 && reuse(rng) == 0;
        r.expert.push_back(again ? r.expert.back() : loaded[static_cast<std::size_t>(j)]);
        r.ncols.push_back(mixed ? width(rng) : columns);
        std::shuffle(all_columns.begin(), all_columns.end(), rng);
        std::array<std::int32_t, om::kMaxColumns> picked{};
        std::copy_n(all_columns.begin(), r.ncols.back(), picked.begin());
        r.column.push_back(picked);
    }
    return r;
}

// Plays the device's side of the CPU channel: publishes the request and waits for the service's answer.
void serve_on_cpu(const om::CpuMissService& service, const ops::MoeCpuChannel& channel, const Request& r,
                  std::uint32_t sequence) {
    om::MissRequest& request = *channel.request;
    request.layer            = channel.layer;
    request.jobs             = static_cast<std::int32_t>(r.expert.size());
    for (std::size_t j = 0; j < r.expert.size(); ++j) {
        request.expert[j] = r.expert[j];
        request.ncols[j]  = r.ncols[j];
        std::copy(r.column[j].begin(), r.column[j].end(), request.column[j]);
    }
    std::atomic_ref<std::uint32_t>(request.sequence).store(sequence, std::memory_order_release);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (std::atomic_ref<const std::uint32_t>(*channel.done).load(std::memory_order_acquire) != sequence) {
        check(service.failure().empty(), "the CPU miss service failed: " + service.failure());
        check(std::chrono::steady_clock::now() < deadline, "the CPU miss service did not answer in 120 s");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// The bench's outputs without the switches: each grid shape's, and a digest of each drawn call's.
struct BenchReference {
    std::vector<std::vector<std::uint16_t>> shapes;
    std::vector<std::uint64_t> drawn;
};
void bench_variant(const Library& library, BenchReference& reference, bool profiled);
void leg_bench(const BenchReference& reference);
void layer_bench();

// The bench's layer: random Q8_0 records (Swift Q8's format) of its experts, and x, from one seed.
constexpr QType kBenchFormat = QType::GGML_REC_Q8_0_Q8_0;
constexpr int kBenchExperts = 32, kBenchColumns = 64;
struct BenchData {
    std::uint64_t bytes = 0, stride = 0; // a record's, and the records' stride
    std::vector<std::vector<std::uint8_t>> records;
    std::vector<const std::uint8_t*> slots; // [kExperts]: null past the bench's experts
    std::vector<std::uint16_t> x;            // BF16 [kBenchColumns][kH]
};
BenchData bench_data() {
    std::mt19937 rng(7);
    BenchData out;
    out.bytes  = om::record_geometry(kBenchFormat, kShape).bytes;
    out.stride = (out.bytes + 255) / 256 * 256;
    out.slots.assign(kExperts, nullptr);
    for (int e = 0; e < kBenchExperts; ++e) {
        out.records.push_back(random_record(kBenchFormat, rng, kShape));
        out.slots[static_cast<std::size_t>(e)] = out.records.back().data();
    }
    std::normal_distribution<float> normal(0.0F, 1.0F);
    out.x.resize(static_cast<std::size_t>(kBenchColumns) * kH);
    for (std::uint16_t& v : out.x) { v = bf16_bits(normal(rng)); }
    return out;
}

// The server's calls: 400 drawn (seeded) from its histograms (run 20261216-1922, 469k and 30k, 261k calls): experts a
// call 1: 10.5%, 2: 11.4%, 3-4: 22.2%, 5-8: 32.6%, 9-12: 13.7%, 13-16: 5.2%, 17-32: 4.3%, more: 0.1% (as 32), uniform
// within a bucket; each expert's columns 1: 62.6%, 2: 22.7%, 3: 7.8%, 4: 3.5%, 5-8: 3.4%; a round of 3 tokens 7 times in
// 10, else 4 (at least the widest expert's columns), an expert's columns consecutive tokens from a drawn one.
struct DrawnCall {
    std::vector<std::int32_t> expert, ncols;
    std::vector<std::array<std::int32_t, NINFER_PEER_JOB_COLUMNS>> column;
};
// `long_context`: the calls at 469k (run 20261217-0037: 12.41 entries and 3.60 x columns a call, ~1.66 columns an
// expert): one expert more 7 times in 10 (7.5 experts a call), and a round of 4 tokens 6 times in 10.
constexpr int kDrawn = 400;
std::vector<DrawnCall> drawn_calls(double& experts_sum, double& entries_sum, bool long_context = false) {
    constexpr std::array<std::pair<int, int>, 8> kExpertRange = {{{1, 1}, {2, 2}, {3, 4}, {5, 8}, {9, 12}, {13, 16}, {17, 32}, {32, 32}}};
    constexpr std::array<std::pair<int, int>, 5> kColumnRange = {{{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 8}}};
    std::mt19937 draw(11);
    std::discrete_distribution<int> experts_bucket({10.5, 11.4, 22.2, 32.6, 13.7, 5.2, 4.3, 0.1});
    std::discrete_distribution<int> columns_bucket({62.6, 22.7, 7.8, 3.5, 3.4});
    std::vector<DrawnCall> drawn(kDrawn);
    experts_sum = entries_sum = 0.0;
    for (DrawnCall& d : drawn) {
        const auto [elo, ehi] = kExpertRange[static_cast<std::size_t>(experts_bucket(draw))];
        int experts           = std::uniform_int_distribution<int>(elo, ehi)(draw);
        if (long_context && experts < kBenchExperts && std::uniform_int_distribution<int>(0, 9)(draw) < 7) { ++experts; }
        int widest = 0;
        for (int e = 0; e < experts; ++e) {
            const auto [clo, chi] = kColumnRange[static_cast<std::size_t>(columns_bucket(draw))];
            d.ncols.push_back(std::uniform_int_distribution<int>(clo, chi)(draw));
            widest = std::max(widest, d.ncols.back());
        }
        const int three = long_context ? 4 : 7; // rounds of 3 tokens in 10
        const int tokens = std::max(std::uniform_int_distribution<int>(0, 9)(draw) < three ? 3 : 4, widest);
        for (int e = 0; e < experts; ++e) {
            const int start = std::uniform_int_distribution<int>(0, tokens - 1)(draw);
            std::array<std::int32_t, NINFER_PEER_JOB_COLUMNS> c{};
            for (int k = 0; k < d.ncols[static_cast<std::size_t>(e)]; ++k) { c[static_cast<std::size_t>(k)] = (start + k) % tokens; }
            d.expert.push_back(e);
            d.column.push_back(c);
            entries_sum += d.ncols[static_cast<std::size_t>(e)];
        }
        experts_sum += experts;
    }
    return drawn;
}

// A 64-bit FNV-1a digest of every column a call answers in y ([jobs * 8][kH]).
std::uint64_t digest_of(const std::uint16_t* y, const std::vector<std::int32_t>& ncols) {
    std::uint64_t digest = 0xCBF29CE484222325ULL;
    const auto* out      = reinterpret_cast<const std::uint8_t*>(y);
    for (std::size_t j = 0; j < ncols.size(); ++j) {
        for (int c = 0; c < ncols[j]; ++c) {
            const std::uint8_t* at = out + (j * om::kMaxColumns + static_cast<std::size_t>(c)) * kH * 2;
            for (int b = 0; b < kH * 2; ++b) { digest = (digest ^ at[b]) * 0x100000001B3ULL; }
        }
    }
    return digest;
}

// --bench: the narrow call's time on device 0 against its floor. One layer of random Q8_0 records (Swift Q8's format),
// every record loaded first; then calls of E experts x C columns each, every expert reading the same C columns, and
// calls whose experts share out a round of 3 tokens, 1 or 2 each (a decode round at 469k hands the peer about 6
// experts of 1 or 2 of its 3 tokens), 200 a shape after 20 not counted. Per call: the library's host time up to its
// last enqueue and the peer's stream (ninfer_peer_narrow_timing), and the floor, the records' bytes at 900 GB/s. A fit
// over the expert counts at each width splits the stream's time into a fixed part and a part per expert. Last, 400 calls
// drawn from the server's histograms, whose call-weighted mean is the figure to set against the server's. The
// library's narrow switches (NINFER_PEER_NARROW_FIT, NINFER_PEER_NARROW_REGISTERS, NINFER_PEER_GATHER_ONCE,
// NINFER_PEER_FUSED_INPUT, read when a peer opens) run the same calls, and every call's
// outputs must equal those of the run without them, bit for bit; after each set, the calls at 469k with the library's
// stage split (NINFER_PEER_NARROW_PROFILE).
int bench(const Library& library) {
    // NINFER_TEST_PEER_BENCH_AT_469K=1 (for a profiler, the component's `profila`): only the calls at 469k, with
    // serve.sh's switches, timed and not compared.
    if (const char* only = std::getenv("NINFER_TEST_PEER_BENCH_AT_469K"); only != nullptr && std::strcmp(only, "1") == 0) {
        check(setenv("NINFER_PEER_NARROW_FIT", "1", 1) == 0 && setenv("NINFER_PEER_FUSED_INPUT", "1", 1) == 0, "setenv");
        BenchReference unused;
        bench_variant(library, unused, true);
        return 0;
    }
    // The switches, read when a peer opens; each line adds to the one before (the steps of the narrow call's cut).
    constexpr std::array<const char*, 5> kSwitches = {"NINFER_PEER_NARROW_FIT", "NINFER_PEER_NARROW_REGISTERS",
                                                      "NINFER_PEER_GATHER_ONCE", "NINFER_PEER_FUSED_INPUT",
                                                      "NINFER_PEER_NARROW_PROFILE"};
    constexpr std::size_t kProfile = kSwitches.size() - 1;
    constexpr std::array<std::array<bool, kProfile>, 5> kSteps = {{{false, false, false, false},
                                                                   {true, false, false, false},
                                                                   {true, true, false, false},
                                                                   {true, false, true, false},
                                                                   {true, false, false, true}}};
    BenchReference reference; // the outputs of each call without the switches
    for (const auto& step : kSteps) {
        std::string named;
        for (std::size_t s = 0; s < step.size(); ++s) {
            check(setenv(kSwitches[s], step[s] ? "1" : "0", 1) == 0, "setenv");
            if (step[s]) { named += std::string(named.empty() ? "" : " ") + kSwitches[s] + "=1"; }
        }
        std::printf("bench: %s\n", named.empty() ? "no switch" : named.c_str());
        bench_variant(library, reference, false);
        // The server's calls once more with the library's stage split, printed when it closes.
        check(setenv(kSwitches[kProfile], "1", 1) == 0, "setenv");
        std::fflush(stdout);
        bench_variant(library, reference, true);
        check(setenv(kSwitches[kProfile], "0", 1) == 0, "setenv");
    }
    for (const char* name : kSwitches) { (void)unsetenv(name); }
    leg_bench(reference);
    layer_bench();
    return 0;
}

// --bench's layer calls: with NINFER_TEST_PEER_LIBRARY and a second device, the primary's narrow call as a decode
// round's layer makes it at 469k, on device 0 through moe_experts_narrow: its plan publishes the misses to
// PeerMissService (the peer on device 1, serve.sh's NINFER_PEER_NARROW_FIT and NINFER_PEER_FUSED_INPUT), its own
// kernels compute the resident experts, and its wait places the peer's outputs. 400 calls drawn (seeded) from run
// 20261216-2315's counters: resident experts a call 0: 0.1%, 1: 0.6%, 2: 1.4%, 3-4: 6.3%, 5-8: 26.3%, 9-12: 29.7%,
// 13-16: 17.1%, more: 18.5% (as 17-24), their columns 1: 61.9%, 2: 23.9%, 3: 7.7%, 4: 3.3%, more: 3.2%; the peer's
// experts a call and their columns as that run's last request counted them (and 4% of the calls with none); a round of
// 3 tokens 7 times in 10, else 4; an expert's columns consecutive tokens. Each call once a pass, five passes after one
// not counted, 200 us apart. On device 0's clock: the whole call (two events), and the channel's counters (the plan up
// to the publish, this GPU's own work after it, its wait on the peer, the leg); then the same calls with their
// resident experts alone and no channel: this GPU's experts against their floor, the records' bytes at 1 TB/s. Every
// call's outputs equal those of the same call with every expert resident, bit for bit.
void layer_bench() {
    const char* path = std::getenv("NINFER_TEST_PEER_LIBRARY");
    int devices      = 0;
    if (path == nullptr || *path == '\0' || cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("bench: no layer calls (they need NINFER_TEST_PEER_LIBRARY and a second device)\n");
        return;
    }
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    // Experts 0..39 are held by device 0, 40..63 are its misses (the peer's).
    constexpr int kLayerExperts = 64, kHeld = 40, kTopK = 64, kTokens = 4, kCalls = 400, kPasses = 5, kGapUs = 200;
    constexpr int kEntries = kTopK * kTokens;
    std::mt19937 rng(13);
    const std::uint64_t bytes = om::record_geometry(kBenchFormat, kShape).bytes, stride = (bytes + 255) / 256 * 256;
    const Mapped bank(stride * kLayerExperts);
    auto* host = static_cast<std::uint8_t*>(bank.p);
    std::vector<const std::uint8_t*> slots(kExperts, nullptr);
    for (int e = 0; e < kLayerExperts; ++e) {
        const std::vector<std::uint8_t> record = random_record(kBenchFormat, rng, kShape);
        std::memcpy(host + stride * static_cast<std::size_t>(e), record.data(), record.size());
        slots[static_cast<std::size_t>(e)] = host + stride * static_cast<std::size_t>(e);
    }
    void* mapped_bank = nullptr;
    cuda_ok(cudaHostGetDevicePointer(&mapped_bank, bank.p, 0), "cudaHostGetDevicePointer");
    DeviceBuffer frames(stride * kLayerExperts);
    frames.copy_from_host(host, stride * kLayerExperts);
    // Two frame tables: the misses' marked -1, or every expert of the bench held.
    std::vector<std::int32_t> split(kExperts, -1), held(kExperts, -1);
    for (int e = 0; e < kLayerExperts; ++e) {
        split[static_cast<std::size_t>(e)] = e < kHeld ? e : -1;
        held[static_cast<std::size_t>(e)]  = e;
    }
    DeviceBuffer split_table(kExperts * 4), held_table(kExperts * 4);
    split_table.copy_from_host(split.data(), kExperts * 4);
    held_table.copy_from_host(held.data(), kExperts * 4);

    // The calls: their tokens, and each expert's first token and columns.
    struct LayerCall {
        int tokens = 0;
        std::vector<std::int32_t> expert, first, ncols;
        int resident = 0; // the first `resident` experts are device 0's
    };
    const auto pick = [&](const std::vector<double>& weights, const std::vector<std::pair<int, int>>& ranges) {
        const auto [lo, hi] = ranges[static_cast<std::size_t>(std::discrete_distribution<int>(weights.begin(), weights.end())(rng))];
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    const std::vector<std::pair<int, int>> column_ranges = {{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 8}};
    std::vector<LayerCall> calls(kCalls);
    double resident_experts = 0.0, resident_entries = 0.0, miss_experts = 0.0;
    for (LayerCall& c : calls) {
        c.tokens         = std::uniform_int_distribution<int>(0, 9)(rng) < 7 ? 3 : 4;
        const int mine   = pick({0.1, 0.6, 1.4, 6.3, 26.3, 29.7, 17.1, 18.5}, {{0, 0}, {1, 1}, {2, 2}, {3, 4}, {5, 8}, {9, 12}, {13, 16}, {17, 24}});
        const int theirs = pick({453, 1875, 1903, 3280, 3306, 479, 37}, {{0, 0}, {1, 1}, {2, 2}, {3, 4}, {5, 8}, {9, 12}, {13, 16}});
        std::vector<std::int32_t> ids(kLayerExperts);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.begin() + kHeld, rng);
        std::shuffle(ids.begin() + kHeld, ids.end(), rng);
        const auto add = [&](std::int32_t e, int n) {
            n = std::min(n, c.tokens);
            c.expert.push_back(e);
            c.ncols.push_back(n);
            c.first.push_back(std::uniform_int_distribution<int>(0, c.tokens - n)(rng));
        };
        for (int i = 0; i < mine; ++i) {
            add(ids[static_cast<std::size_t>(i)], pick({61.9, 23.9, 7.7, 3.3, 3.2}, column_ranges));
            resident_entries += c.ncols.back();
        }
        c.resident = mine;
        for (int i = 0; i < theirs; ++i) { add(ids[static_cast<std::size_t>(kHeld + i)], pick({29834, 10880, 1472, 192, 30}, column_ranges)); }
        resident_experts += mine;
        miss_experts += theirs;
    }
    // A call's dispatch (moe_dispatch's arrays): its experts (all, or the resident ones) in ascending id, an expert's
    // entries in token order; entry t * kTopK + slot, each token's slots handed out in expert order.
    const std::size_t dispatch_bytes = ops::moe_dispatch_bytes(kExperts, kEntries);
    const auto dispatch_of = [&](const LayerCall& c, bool resident_only, std::vector<std::int32_t>& words) {
        words.assign(dispatch_bytes / 4, 0);
        const ops::MoeDispatch d = ops::carve_moe_dispatch(words.data(), kExperts, kEntries);
        std::vector<int> order;
        for (int i = 0; i < (resident_only ? c.resident : static_cast<int>(c.expert.size())); ++i) { order.push_back(i); }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return c.expert[static_cast<std::size_t>(a)] < c.expert[static_cast<std::size_t>(b)]; });
        std::array<int, kTokens> slot{};
        int at = 0, jobs = 0;
        for (const int i : order) {
            const auto k = static_cast<std::size_t>(i);
            d.counts[c.expert[k]] = c.ncols[k];
            d.jobs[jobs++]        = c.expert[k];
            for (int t = c.first[k]; t < c.first[k] + c.ncols[k]; ++t) { d.entries[at++] = t * kTopK + slot[static_cast<std::size_t>(t)]++; }
        }
        for (int e = 0, sum = 0; e <= kExperts; ++e) {
            d.offsets[e] = sum;
            if (e < kExperts) { sum += d.counts[e]; }
        }
        *d.job_count = jobs;
        return jobs;
    };
    // Each call's two dispatches (with its misses, and its resident experts alone), on device 0.
    DeviceBuffer dispatches(dispatch_bytes * kCalls * 2);
    std::vector<int> jobs_with(kCalls), jobs_alone(kCalls);
    {
        std::vector<std::int32_t> words;
        for (int i = 0; i < kCalls; ++i) {
            jobs_with[static_cast<std::size_t>(i)] = dispatch_of(calls[static_cast<std::size_t>(i)], false, words);
            dispatches.copy_from_host(words.data(), dispatch_bytes, dispatch_bytes * static_cast<std::size_t>(2 * i));
            jobs_alone[static_cast<std::size_t>(i)] = dispatch_of(calls[static_cast<std::size_t>(i)], true, words);
            dispatches.copy_from_host(words.data(), dispatch_bytes, dispatch_bytes * static_cast<std::size_t>(2 * i + 1));
        }
    }
    std::vector<std::uint16_t> host_x(static_cast<std::size_t>(kH) * kTokens);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (std::uint16_t& v : host_x) { v = bf16_bits(normal(rng)); }
    DeviceBuffer x(host_x.size() * 2), outputs(static_cast<std::size_t>(kH) * kEntries * 2);
    x.copy_from_host(host_x.data(), host_x.size() * 2);
    DeviceBuffer workspace(ops::moe_experts_narrow_workspace_bytes(kShape, kLayerExperts, kEntries, kTokens, true));
    const Mapped error(64);
    std::memset(error.p, 0, 64);
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    cudaEvent_t begin = nullptr, end = nullptr;
    cuda_ok(cudaEventCreate(&begin), "cudaEventCreate");
    cuda_ok(cudaEventCreate(&end), "cudaEventCreate");

    check(setenv("NINFER_PEER_NARROW_FIT", "1", 1) == 0 && setenv("NINFER_PEER_FUSED_INPUT", "1", 1) == 0, "setenv");
    om::PeerMissService::Options options;
    options.device      = "1";
    options.library     = path;
    options.vram_bytes  = stride * (kMaxJobs + 8); // the library holds one call's jobs at least
    options.max_jobs    = kMaxJobs;
    options.max_columns = kBenchColumns;
    options.experts     = kExperts;
    options.shape       = kShape;
    std::vector<om::CpuMissService::Layer> layers = {
        {.records = nullptr, .record_stride = stride, .format = kBenchFormat, .slots = slots.data()}};
    om::PeerMissService service(layers, options);
    ops::MoeCpuChannel channel = service.channel(0);
    channel.pcie_divisor       = 0; // every miss to the peer, as the server's decode

    // One call: with the channel (its misses to the peer), with every expert held (the reference), or its resident
    // experts alone. Its time on device 0's clock, in microseconds.
    enum class Mode : std::uint8_t { Peer, Held, Alone };
    const auto run = [&](int i, Mode mode) {
        const LayerCall& c = calls[static_cast<std::size_t>(i)];
        ops::MoeExpertSource source;
        source.format        = kBenchFormat;
        source.frame_base    = static_cast<const std::uint8_t*>(frames.p);
        source.frames        = static_cast<const std::int32_t*>(mode == Mode::Peer ? split_table.p : held_table.p);
        source.host_records  = static_cast<const std::uint8_t*>(mapped_bank);
        source.record_stride = stride;
        source.precast_input = true;
        source.error         = static_cast<std::uint32_t*>(error.p);
        if (mode == Mode::Peer) { source.cpu = channel; }
        const int jobs = mode == Mode::Alone ? jobs_alone[static_cast<std::size_t>(i)] : jobs_with[static_cast<std::size_t>(i)];
        const ops::MoeDispatch d = ops::carve_moe_dispatch(
            static_cast<std::uint8_t*>(dispatches.p) + dispatch_bytes * static_cast<std::size_t>(2 * i + (mode == Mode::Alone ? 1 : 0)),
            kExperts, kEntries);
        const Tensor xt(x.p, DType::BF16, {kH, c.tokens});
        Tensor out(outputs.p, DType::BF16, {kH, kTopK * c.tokens});
        cuda_ok(cudaEventRecord(begin, stream), "cudaEventRecord");
        if (jobs > 0) { ops::moe_experts_narrow(kShape, xt, d, source, kTopK, jobs, workspace.p, out, stream); }
        cuda_ok(cudaEventRecord(end, stream), "cudaEventRecord");
        cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        check(service.failure().empty(), "the peer miss service failed: " + service.failure());
        float ms = 0.0F;
        cuda_ok(cudaEventElapsedTime(&ms, begin, end), "cudaEventElapsedTime");
        const auto gap = std::chrono::steady_clock::now() + std::chrono::microseconds(kGapUs);
        while (std::chrono::steady_clock::now() < gap) {}
        return static_cast<double>(ms) * 1e3;
    };
    // The outputs of a call's entries (every token's slots it used).
    const auto entries_of = [&](const LayerCall& c) {
        std::vector<std::uint16_t> all(static_cast<std::size_t>(kH) * kTopK * static_cast<std::size_t>(c.tokens));
        outputs.copy_to_host(all.data(), all.size() * 2);
        std::array<int, kTokens> used{};
        for (std::size_t k = 0; k < c.expert.size(); ++k) {
            for (int t = c.first[k]; t < c.first[k] + c.ncols[k]; ++t) { ++used[static_cast<std::size_t>(t)]; }
        }
        std::vector<std::uint16_t> out;
        for (int t = 0; t < c.tokens; ++t) {
            for (int s = 0; s < used[static_cast<std::size_t>(t)]; ++s) {
                const auto* at = all.data() + static_cast<std::size_t>(t * kTopK + s) * kH;
                out.insert(out.end(), at, at + kH);
            }
        }
        return out;
    };
    const double n = static_cast<double>(kCalls) * kPasses;
    const auto per = [&](std::uint64_t ns, std::uint64_t count) { return count != 0 ? static_cast<double>(ns) * 1e-3 / static_cast<double>(count) : 0.0; };
    for (int i = 0; i < kCalls; ++i) { // the pass not counted: every call against its all-held reference
        (void)run(i, Mode::Held);
        const std::vector<std::uint16_t> reference = entries_of(calls[static_cast<std::size_t>(i)]);
        (void)run(i, Mode::Peer);
        check(entries_of(calls[static_cast<std::size_t>(i)]) == reference,
              "layer call " + std::to_string(i) + ": the outputs with the peer differ from those with every expert held");
    }
    service.set_timed(true);
    const om::PeerMissService::NarrowStats before = service.narrow_stats();
    double with_peer = 0.0;
    for (int pass = 0; pass < kPasses; ++pass) {
        for (int i = 0; i < kCalls; ++i) { with_peer += run(i, Mode::Peer); }
    }
    const om::PeerMissService::NarrowStats after = service.narrow_stats();
    service.set_timed(false);
    const std::uint64_t published = after.published - before.published, legs = after.legs - before.legs;
    std::printf("bench: layer calls, %d drawn (%.2f resident experts of %.2f entries and %.2f misses a call) through the "
                "peer on %s: %.1f us a call on device 0's clock; plan %.1f us, own work %.1f us after the publish, wait "
                "on the peer %.1f us; leg %.1f us (%llu of %llu answered before the wait looked)\n",
                kCalls, resident_experts / kCalls, resident_entries / kCalls, miss_experts / kCalls,
                service.device_name().c_str(), with_peer / n, per(after.plan_ns - before.plan_ns, published),
                per(after.own_ns - before.own_ns, published), per(after.wait_ns - before.wait_ns, published),
                per(after.leg_ns - before.leg_ns, legs), static_cast<unsigned long long>(after.ready_legs - before.ready_legs),
                static_cast<unsigned long long>(legs));
    double alone = 0.0;
    for (int pass = 0; pass < kPasses; ++pass) {
        for (int i = 0; i < kCalls; ++i) { alone += run(i, Mode::Alone); }
    }
    std::printf("bench: layer calls, the resident experts alone on device 0: %.1f us a call; floor %.1f us (their records "
                "at 1 TB/s)\n",
                alone / n, static_cast<double>(bytes) * resident_experts / kCalls / 1e12 * 1e6);
    cuda_ok(cudaEventDestroy(begin), "cudaEventDestroy");
    cuda_ok(cudaEventDestroy(end), "cudaEventDestroy");
    cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
    for (const char* name : {"NINFER_PEER_NARROW_FIT", "NINFER_PEER_FUSED_INPUT"}) { (void)unsetenv(name); }
}

// --bench's legs: with NINFER_TEST_PEER_LIBRARY (the other architecture's library, as the server pairs them) and a
// second device, the drawn calls through PeerMissService, the peer on device 1 and the primary on device 0 played by
// this thread: it writes a request's fields, then its sequence, and spins until done holds it; a call's leg is that
// span on the host's clock (the primary's wait adds its own look at done). Between calls it waits kGapUs, as a decode
// round's layer on the primary does before its next request (at 469k a layer takes about 400 us, its peer leg about
// 100). With NINFER_PEER_NARROW_FIT and NINFER_PEER_FUSED_INPUT (serve.sh's), answered by the service thread, then
// with NINFER_PEER_ARMED=1 by the peer's own kernels; every call's outputs equal the bench's (its digest), bit for bit.
void leg_bench(const BenchReference& reference) {
    const char* path = std::getenv("NINFER_TEST_PEER_LIBRARY");
    int devices      = 0;
    if (path == nullptr || *path == '\0' || cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("bench: no legs (they need NINFER_TEST_PEER_LIBRARY and a second device)\n");
        return;
    }
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    const BenchData data = bench_data();
    double experts_sum = 0.0, entries_sum = 0.0;
    const std::vector<DrawnCall> draws = drawn_calls(experts_sum, entries_sum);
    check(reference.drawn.size() == draws.size(), "the legs need the bench's digests");
    constexpr int kPasses = 5, kGapUs = 200;
    for (const bool armed : {false, true}) {
        check(setenv("NINFER_PEER_NARROW_FIT", "1", 1) == 0 && setenv("NINFER_PEER_FUSED_INPUT", "1", 1) == 0 &&
                  setenv("NINFER_PEER_ARMED", armed ? "1" : "0", 1) == 0,
              "setenv");
        om::PeerMissService::Options options;
        options.device      = "1";
        options.library     = path;
        options.vram_bytes  = data.stride * (kBenchExperts + 32);
        options.max_jobs    = kMaxJobs;
        options.max_columns = kBenchColumns;
        options.experts     = kExperts;
        options.shape       = kShape;
        std::vector<om::CpuMissService::Layer> layers = {
            {.records = nullptr, .record_stride = data.stride, .format = kBenchFormat, .slots = data.slots.data()}};
        om::PeerMissService service(layers, options);
        const ops::MoeCpuChannel channel = service.channel(0);
        std::copy(data.x.begin(), data.x.end(), channel.x);
        std::uint32_t sequence = 0;
        // One call: its fields, then its sequence; the leg until done holds it, in microseconds.
        const auto leg = [&](const DrawnCall& d) {
            om::MissRequest& request = *channel.request;
            request.layer            = 0;
            request.jobs             = static_cast<std::int32_t>(d.expert.size());
            for (std::size_t j = 0; j < d.expert.size(); ++j) {
                request.expert[j] = d.expert[j];
                request.ncols[j]  = d.ncols[j];
                std::copy(d.column[j].begin(), d.column[j].end(), request.column[j]);
            }
            ++sequence;
            const auto start = std::chrono::steady_clock::now();
            std::atomic_ref<std::uint32_t>(request.sequence).store(sequence, std::memory_order_release);
            for (std::uint64_t spins = 1; std::atomic_ref<const std::uint32_t>(*channel.done).load(std::memory_order_acquire) != sequence; ++spins) {
                if (spins % (1U << 20U) == 0) {
                    check(service.failure().empty(), "the peer miss service failed: " + service.failure());
                    check(std::chrono::steady_clock::now() - start < std::chrono::seconds(30), "the peer did not answer in 30 s");
                }
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            const auto gap  = std::chrono::steady_clock::now() + std::chrono::microseconds(kGapUs);
            while (std::chrono::steady_clock::now() < gap) {}
            return us;
        };
        // Every record into the peer's cache first: one call naming each expert once.
        DrawnCall all;
        for (int e = 0; e < kBenchExperts; ++e) {
            all.expert.push_back(e);
            all.ncols.push_back(1);
            all.column.push_back({0});
        }
        (void)leg(all);
        for (std::size_t i = 0; i < draws.size(); ++i) { // the pass not counted, and each call's digest
            (void)leg(draws[i]);
            check(digest_of(channel.y, draws[i].ncols) == reference.drawn[i],
                  "leg " + std::to_string(i) + (armed ? " (armed)" : "") + ": the outputs differ from the bench's");
        }
        service.set_timed(true);
        const om::PeerMissService::NarrowStats before = service.narrow_stats();
        double sum = 0.0;
        for (int pass = 0; pass < kPasses; ++pass) {
            for (const DrawnCall& d : draws) { sum += leg(d); }
        }
        const om::PeerMissService::NarrowStats after = service.narrow_stats();
        service.set_timed(false);
        const double calls = static_cast<double>(draws.size()) * kPasses;
        // The library's host time is the calls it answered from the host (all of them without NINFER_PEER_ARMED).
        std::printf("bench: legs, the server's calls through PeerMissService on %s%s: leg %.1f us a call (host clock), "
                    "the peer's stream %.1f us, the library's host time %.1f us\n",
                    service.device_name().c_str(), armed ? " with NINFER_PEER_ARMED=1" : "", sum / calls,
                    static_cast<double>(after.device_ns - before.device_ns) * 1e-3 / calls,
                    static_cast<double>(after.host_ns - before.host_ns) * 1e-3 / calls);
    }
    for (const char* name : {"NINFER_PEER_NARROW_FIT", "NINFER_PEER_FUSED_INPUT", "NINFER_PEER_ARMED"}) { (void)unsetenv(name); }
}

// --bench's variant: the calls below with the switches in the environment. A call's outputs go to `reference` the first
// time and are compared with it afterwards. `profiled`: the drawn calls alone, not compared.
void bench_variant(const Library& library, BenchReference& reference, bool profiled) {
    constexpr QType kFormat = kBenchFormat;
    const BenchData data    = bench_data();
    const std::uint64_t bytes = data.bytes, stride = data.stride;
    const std::vector<const std::uint8_t*>& slots = data.slots;
    const NinferPeerLayer layer{.record_stride = stride, .format = static_cast<std::uint32_t>(kFormat), .experts = kExperts};
    NinferPeerConfig config{};
    config.abi_version  = NINFER_PEER_ABI_VERSION;
    config.device       = 0;
    config.hidden       = kShape.hidden;
    config.intermediate = kShape.intermediate;
    config.layers       = 1;
    config.max_jobs     = kMaxJobs;
    config.max_columns  = kBenchColumns;
    config.layer        = &layer;
    config.vram_bytes   = (bytes + 15) / 16 * 16 * (kBenchExperts + 32);
    NinferPeer* peer    = nullptr;
    check(library.open(&config, &peer) == 0 && peer != nullptr, std::string("ninfer_peer_open: ") + library.error(nullptr));
    const Mapped x(static_cast<std::size_t>(kBenchColumns) * kH * 2);
    const Mapped y(static_cast<std::size_t>(kMaxJobs) * om::kMaxColumns * kH * 2);
    std::copy(data.x.begin(), data.x.end(), static_cast<std::uint16_t*>(x.p));
    // E experts of C columns each. tokens 0: the columns of a round of C tokens, every expert reading all of them;
    // else a round of `tokens` tokens whose columns the experts share out, expert e's k-th the token (e C + k) mod
    // tokens (a decode round at 469k: about 6 experts a call, of 1 or 2 of the round's 3 tokens).
    const auto call_of = [&](int experts, int columns, int tokens, std::vector<std::int32_t>& expert,
                             std::vector<std::int32_t>& ncols,
                             std::vector<std::array<std::int32_t, NINFER_PEER_JOB_COLUMNS>>& column,
                             std::vector<const std::uint8_t*>& record) {
        expert.clear(), ncols.clear(), column.clear(), record.clear();
        for (int e = 0; e < experts; ++e) {
            expert.push_back(e);
            ncols.push_back(columns);
            std::array<std::int32_t, NINFER_PEER_JOB_COLUMNS> c{};
            for (int k = 0; k < columns; ++k) { c[static_cast<std::size_t>(k)] = tokens == 0 ? k : (e * columns + k) % tokens; }
            column.push_back(c);
            record.push_back(slots[static_cast<std::size_t>(e)]);
        }
        NinferPeerCall call{};
        call.layer  = 0;
        call.jobs   = experts;
        call.expert = expert.data();
        call.ncols  = ncols.data();
        call.column = reinterpret_cast<const std::int32_t (*)[NINFER_PEER_JOB_COLUMNS]>(column.data());
        call.record = record.data();
        call.x      = static_cast<const std::uint16_t*>(x.p);
        call.y      = static_cast<std::uint16_t*>(y.p);
        return call;
    };
    std::vector<std::int32_t> expert, ncols;
    std::vector<std::array<std::int32_t, NINFER_PEER_JOB_COLUMNS>> column;
    std::vector<const std::uint8_t*> record;
    {
        const NinferPeerCall all = call_of(kBenchExperts, 1, 0, expert, ncols, column, record);
        check(library.compute(peer, &all) == 0, std::string("ninfer_peer_compute: ") + library.error(peer));
    }
    std::uint64_t host = 0, device = 0;
    check(library.narrow_timing(peer, 1, &host, &device) == 0, "ninfer_peer_narrow_timing failed");
    std::printf("bench: %s records of %llu bytes; floor = the records' bytes at 900 GB/s\n", format_name(kFormat),
                static_cast<unsigned long long>(bytes));
    std::size_t shape = 0; // the call's place in `reference`
    // Each group: columns an expert and the round's tokens (0: shared), at the expert counts given.
    struct Group {
        int columns, tokens;
        std::vector<int> experts;
    };
    const std::vector<Group> groups =
        profiled ? std::vector<Group>{}
                 : std::vector<Group>{{1, 0, {1, 2, 4, 8, 16}}, {4, 0, {1, 2, 4, 8, 16}}, {8, 0, {1, 2, 4, 8, 16}},
                                      {1, 3, {2, 4, 6, 8, 12}}, {2, 3, {2, 4, 6, 8, 12}}};
    for (const Group& group : groups) {
        const int columns = group.columns;
        std::vector<std::pair<double, double>> points; // (experts, device us)
        for (const int experts : group.experts) {
            const NinferPeerCall call = call_of(experts, columns, group.tokens, expert, ncols, column, record);
            constexpr int kWarm = 20, kTimed = 200;
            for (int i = 0; i < kWarm; ++i) { check(library.compute(peer, &call) == 0, "ninfer_peer_compute failed"); }
            const auto* out = static_cast<const std::uint16_t*>(y.p);
            const std::vector<std::uint16_t> got(out, out + static_cast<std::size_t>(experts) * om::kMaxColumns * kH);
            if (!profiled) {
                if (shape == reference.shapes.size()) { reference.shapes.push_back(got); }
                check(reference.shapes[shape++] == got, std::to_string(experts) + " experts x " + std::to_string(columns) +
                                                     " columns: the outputs differ from the run without the switches");
            }
            std::uint64_t host0 = 0, device0 = 0, host1 = 0, device1 = 0, loaded = 0, evicted = 0, loaded1 = 0;
            check(library.narrow_timing(peer, 1, &host0, &device0) == 0, "ninfer_peer_narrow_timing failed");
            check(library.records(peer, &loaded, &evicted) == 0, "ninfer_peer_records failed");
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < kTimed; ++i) { check(library.compute(peer, &call) == 0, "ninfer_peer_compute failed"); }
            const double wall =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kTimed;
            check(library.narrow_timing(peer, 1, &host1, &device1) == 0, "ninfer_peer_narrow_timing failed");
            check(library.records(peer, &loaded1, &evicted) == 0 && loaded1 == loaded, "a bench call loaded records");
            const double dev   = static_cast<double>(device1 - device0) * 1e-3 / kTimed;
            const double hst   = static_cast<double>(host1 - host0) * 1e-3 / kTimed;
            const double floor = static_cast<double>(bytes) * experts / 900e9 * 1e6;
            const std::string of = group.tokens == 0 ? "" : " of " + std::to_string(group.tokens) + " tokens";
            std::printf("bench: %2d experts x %d columns%s: V100 stream %7.1f us, host %5.1f us, call %7.1f us; floor %6.1f "
                        "us (%.0f GB/s on the stream)\n",
                        experts, columns, of.c_str(), dev, hst, wall, floor, static_cast<double>(bytes) * experts / (dev * 1e3));
            points.emplace_back(experts, dev);
        }
        if (points.size() < 2) { continue; } // no line through one point
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const auto& [px, py] : points) { sx += px, sy += py, sxx += px * px, sxy += px * py; }
        const auto n      = static_cast<double>(points.size());
        const double per  = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        const double base = (sy - per * sx) / n;
        std::printf("bench: %d columns%s: stream = %.1f us + %.2f us an expert (the floor's %.2f us an expert)\n", columns,
                    group.tokens == 0 ? "" : (" of " + std::to_string(group.tokens) + " tokens").c_str(), base, per,
                    static_cast<double>(bytes) / 900e9 * 1e6);
    }

    // The server's calls (drawn_calls). The figures are means over the calls, each call once a pass, five passes after
    // one not counted; a call's outputs (every column it answers) are compared with the run without the switches by
    // their digest.
    struct Drawn {
        std::vector<const std::uint8_t*> record;
        NinferPeerCall call{};
    };
    constexpr int kPasses = 5;
    double experts_sum = 0.0, entries_sum = 0.0;
    // The profiled pass takes the calls at 469k (the long context's share of experts and tokens).
    const std::vector<DrawnCall> draws = drawn_calls(experts_sum, entries_sum, profiled);
    std::vector<Drawn> drawn(draws.size());
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const DrawnCall& c = draws[i];
        Drawn& d           = drawn[i];
        for (const std::int32_t e : c.expert) { d.record.push_back(slots[static_cast<std::size_t>(e)]); }
        d.call.layer  = 0;
        d.call.jobs   = static_cast<std::int32_t>(c.expert.size());
        d.call.expert = c.expert.data();
        d.call.ncols  = c.ncols.data();
        d.call.column = reinterpret_cast<const std::int32_t (*)[NINFER_PEER_JOB_COLUMNS]>(c.column.data());
        d.call.record = d.record.data();
        d.call.x      = static_cast<const std::uint16_t*>(x.p);
        d.call.y      = static_cast<std::uint16_t*>(y.p);
    }
    for (std::size_t i = 0; i < drawn.size(); ++i) { // the pass not counted, and each call's digest
        const Drawn& d = drawn[i];
        check(library.compute(peer, &d.call) == 0, std::string("ninfer_peer_compute: ") + library.error(peer));
        if (profiled) { continue; }
        const std::uint64_t digest = digest_of(static_cast<const std::uint16_t*>(y.p), draws[i].ncols);
        if (i == reference.drawn.size()) { reference.drawn.push_back(digest); }
        check(reference.drawn[i] == digest,
              "drawn call " + std::to_string(i) + ": the outputs differ from the run without the switches");
    }
    std::uint64_t host0 = 0, device0 = 0, host1 = 0, device1 = 0;
    check(library.narrow_timing(peer, 1, &host0, &device0) == 0, "ninfer_peer_narrow_timing failed");
    const auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < kPasses; ++pass) {
        for (const Drawn& d : drawn) { check(library.compute(peer, &d.call) == 0, "ninfer_peer_compute failed"); }
    }
    const double calls = static_cast<double>(kDrawn) * kPasses;
    const double wall  = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls;
    check(library.narrow_timing(peer, 1, &host1, &device1) == 0, "ninfer_peer_narrow_timing failed");
    const double mean_experts = experts_sum / kDrawn;
    std::printf("bench: the server's calls%s, %d drawn (%.2f experts a call, %.2f columns an expert): V100 stream %.1f us a "
                "call, host %.1f us, call %.1f us; floor %.1f us\n",
                profiled ? " at 469k (profiled)" : "", kDrawn, mean_experts, entries_sum / experts_sum,
                static_cast<double>(device1 - device0) * 1e-3 / calls,
                static_cast<double>(host1 - host0) * 1e-3 / calls, wall,
                static_cast<double>(bytes) * mean_experts / 900e9 * 1e6);
    check(library.close(peer) == 0, std::string("ninfer_peer_close: ") + library.error(nullptr));
}

} // namespace

int main(int argc, char** argv) {
    check(argc >= 2, "usage: ninfer_peer_experts_test <path of libninfer_peer_experts.so> [--bench]");
    if (argc >= 3 && std::string(argv[2]) == "--bench") { return bench(Library(argv[1])); }
    int devices = 0;
    check(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "no usable CUDA device");
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");

    std::mt19937 rng(3606);
    const char* artifact = std::getenv("NINFER_TEST_QWEN4EXP_ARTIFACT");
    const bool real      = artifact != nullptr && *artifact != '\0';
    std::vector<Layer> layers = real ? real_layers(artifact) : random_layers(rng);
    std::printf("records: %s\n", real ? artifact : "random (NINFER_TEST_QWEN4EXP_ARTIFACT not set)");

    std::vector<om::CpuMissService::Layer> cpu_layers;
    std::vector<NinferPeerLayer> peer_layers;
    std::uint64_t frame_bytes = 0;
    for (Layer& layer : layers) {
        layer.index();
        cpu_layers.push_back({.records = nullptr, .record_stride = layer.record_stride, .format = layer.format, .slots = layer.slots.data()});
        peer_layers.push_back({.record_stride = layer.record_stride, .format = static_cast<std::uint32_t>(layer.format), .experts = kExperts});
        frame_bytes = std::max(frame_bytes, (om::record_geometry(layer.format, kShape).bytes + 15) / 16 * 16);
    }

    om::CpuMissService::Options options;
    options.max_jobs    = kMaxJobs;
    options.max_columns = kMaxColumns;
    options.shape       = kShape;
    const om::CpuMissService service(cpu_layers, options);

    const Library library(argv[1]);
    NinferPeerConfig config{};
    config.abi_version  = NINFER_PEER_ABI_VERSION;
    config.device       = 0;
    config.hidden       = kShape.hidden;
    config.intermediate = kShape.intermediate;
    config.layers       = static_cast<std::int32_t>(peer_layers.size());
    config.max_jobs     = kMaxJobs;
    config.max_columns  = kMaxColumns;
    config.layer        = peer_layers.data();
    config.vram_bytes   = frame_bytes * kCacheFrames;
    NinferPeer* peer    = nullptr;
    check(library.open(&config, &peer) == 0 && peer != nullptr, std::string("ninfer_peer_open: ") + library.error(nullptr));

    // A configuration the library must refuse, with a reason.
    {
        NinferPeerConfig small = config;
        small.vram_bytes       = frame_bytes * (kMaxJobs - 1);
        NinferPeer* refused    = nullptr;
        check(library.open(&small, &refused) != 0 && refused == nullptr && *library.error(nullptr) != '\0',
              "a budget below one call's experts was accepted");
    }

    const Mapped y_peer(static_cast<std::size_t>(kMaxJobs) * om::kMaxColumns * kH * 2);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uint32_t sequence = 0;
    int requests           = 0;
    // The first layer once more at the end: by then the other layers' experts have taken its frames.
    std::vector<int> order(layers.size());
    std::iota(order.begin(), order.end(), 0);
    order.push_back(0);
    for (const int l : order) {
        const ops::MoeCpuChannel channel = service.channel(l);
        std::vector<Request> cases;
        for (const int jobs : {1, 8, 64}) {
            for (const int columns : {1, 8}) {
                cases.push_back(make_request(std::to_string(jobs) + " jobs x " + std::to_string(columns), jobs, columns, false, rng));
            }
        }
        cases.push_back(make_request("40 jobs of mixed widths", 40, 0, true, rng));
        for (const Request& r : cases) {
            for (std::size_t i = 0; i < static_cast<std::size_t>(kMaxColumns) * kH; ++i) { channel.x[i] = bf16_bits(normal(rng)); }
            std::memset(const_cast<std::uint16_t*>(channel.y), 0xEE, static_cast<std::size_t>(kMaxJobs) * om::kMaxColumns * kH * 2);
            std::memset(y_peer.p, 0xFF, static_cast<std::size_t>(kMaxJobs) * om::kMaxColumns * kH * 2);
            serve_on_cpu(service, channel, r, ++sequence);

            std::vector<const std::uint8_t*> records;
            for (const std::int32_t e : r.expert) { records.push_back(layers[static_cast<std::size_t>(l)].slots[static_cast<std::size_t>(e)]); }
            NinferPeerCall call{};
            call.layer  = l;
            call.jobs   = static_cast<std::int32_t>(r.expert.size());
            call.expert = r.expert.data();
            call.ncols  = r.ncols.data();
            call.column = reinterpret_cast<const std::int32_t (*)[NINFER_PEER_JOB_COLUMNS]>(r.column.data());
            call.record = records.data();
            call.x      = channel.x;
            call.y      = static_cast<std::uint16_t*>(y_peer.p);
            check(library.compute(peer, &call) == 0, std::string("ninfer_peer_compute: ") + library.error(peer));
            // Its experts are now held: the same call again loads nothing. The records past the cache's frames each
            // displaced one.
            std::uint64_t loaded = 0, evicted = 0, loaded_again = 0, evicted_again = 0;
            check(library.records(peer, &loaded, &evicted) == 0, "ninfer_peer_records failed");
            check(library.compute(peer, &call) == 0, std::string("ninfer_peer_compute: ") + library.error(peer));
            check(library.records(peer, &loaded_again, &evicted_again) == 0, "ninfer_peer_records failed");
            check(loaded > 0 && loaded_again == loaded && evicted_again == evicted, "a repeated call loaded records");
            check(evicted == (loaded > kCacheFrames ? loaded - kCacheFrames : 0), "evictions do not follow from the loads");

            const std::string where = layers[static_cast<std::size_t>(l)].name + ", " + r.name;
            for (std::size_t j = 0; j < r.expert.size(); ++j) {
                for (int c = 0; c < r.ncols[j]; ++c) {
                    const std::size_t at = (j * om::kMaxColumns + static_cast<std::size_t>(c)) * kH;
                    check(std::memcmp(channel.y + at, static_cast<const std::uint16_t*>(y_peer.p) + at, static_cast<std::size_t>(kH) * 2) == 0,
                          where + ": job " + std::to_string(j) + " column " + std::to_string(c) +
                              " differs between the peer and the CPU");
                }
            }
            ++requests;
        }
        std::printf("%s (%s): the peer equals the CPU\n", layers[static_cast<std::size_t>(l)].name.c_str(),
                    format_name(layers[static_cast<std::size_t>(l)].format));
    }
    check(service.served_requests() == static_cast<std::uint64_t>(requests), "the CPU service did not serve every request");

    // ninfer_peer_primary: a cache of 40 frames full of experts 0..39 (of the test's 64), the primary holding 20..39.
    // Eight more experts then displace eight of 20..39, the least recently used of them, not 0..7; experts 0..15
    // are still there (a call of them loads nothing). Without the table the same calls displace 0..7.
    {
        const auto run = [&](bool hint) {
            NinferPeerConfig small = config;
            small.max_jobs         = 16;
            small.vram_bytes       = frame_bytes * 40;
            NinferPeer* p          = nullptr;
            check(library.open(&small, &p) == 0 && p != nullptr, std::string("ninfer_peer_open: ") + library.error(nullptr));
            std::vector<std::int32_t> table(kExperts * layers.size(), -1);
            for (int i = 20; i < 40; ++i) { table[static_cast<std::size_t>(i * (kExperts / kLoaded))] = i; }
            if (hint) { check(library.primary(p, table.data(), kExperts) == 0, "ninfer_peer_primary failed"); }
            const ops::MoeCpuChannel channel = service.channel(0);
            const auto ask = [&](int from, int to) { // experts from..to - 1 of the test's, one column each
                std::vector<std::int32_t> expert, ncols;
                std::vector<std::array<std::int32_t, NINFER_PEER_JOB_COLUMNS>> column;
                std::vector<const std::uint8_t*> records;
                for (int i = from; i < to; ++i) {
                    expert.push_back(i * (kExperts / kLoaded));
                    ncols.push_back(1);
                    column.push_back({static_cast<std::int32_t>(i - from)});
                    records.push_back(layers[0].slots[static_cast<std::size_t>(expert.back())]);
                }
                NinferPeerCall call{};
                call.layer  = 0;
                call.jobs   = to - from;
                call.expert = expert.data();
                call.ncols  = ncols.data();
                call.column = reinterpret_cast<const std::int32_t (*)[NINFER_PEER_JOB_COLUMNS]>(column.data());
                call.record = records.data();
                call.x      = channel.x;
                call.y      = static_cast<std::uint16_t*>(y_peer.p);
                std::uint64_t before = 0, after = 0, evicted = 0;
                check(library.records(p, &before, &evicted) == 0, "ninfer_peer_records failed");
                check(library.compute(p, &call) == 0, std::string("ninfer_peer_compute: ") + library.error(p));
                check(library.records(p, &after, &evicted) == 0, "ninfer_peer_records failed");
                return after - before;
            };
            for (int from = 0; from < 40; from += 16) { (void)ask(from, std::min(from + 16, 40)); }
            // Timed from here on: the next call adds host and device time, the others none once it stops.
            std::uint64_t host = 0, device = 0, host_after = 0, device_after = 0;
            check(library.narrow_timing(p, 1, &host, &device) == 0 && host == 0 && device == 0,
                  "ninfer_peer_narrow_timing starts at zero");
            check(ask(40, 48) == 8, "eight new experts are loaded");
            check(library.narrow_timing(p, 0, &host_after, &device_after) == 0 && host_after > 0 && device_after > 0,
                  "a timed call adds host and device time");
            const std::uint64_t reloaded = ask(0, 16);
            check(library.close(p) == 0, std::string("ninfer_peer_close: ") + library.error(nullptr));
            return reloaded;
        };
        check(run(true) == 0, "with the primary's table the records it does not hold stay");
        check(run(false) == 8, "without it the least recently used records leave");
    }

    // A call the library must refuse: it then keeps refusing, with the first reason.
    {
        NinferPeerCall bad{};
        bad.layer = static_cast<std::int32_t>(layers.size());
        bad.jobs  = 1;
        check(library.compute(peer, &bad) != 0 && *library.error(peer) != '\0', "a call on a layer the peer does not have was accepted");
    }
    check(library.close(peer) == 0, std::string("ninfer_peer_close: ") + library.error(nullptr));
    std::printf("peer experts: %d requests, ok\n", requests);
    return 0;
}
