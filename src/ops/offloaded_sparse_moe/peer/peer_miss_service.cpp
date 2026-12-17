// offloaded_moe::PeerMissService (include/ninfer/ops/offloaded_sparse_moe.h): the mapped channel of the CPU miss
// service (src/ops/offloaded_sparse_moe/cpu/miss_service.cpp), answered by the peer library on a second GPU.
//
// The service thread watches the mapped request that moe_experts publishes, hands it to ninfer_peer_compute with the
// host address of each expert's record, and answers with the request's sequence. With NINFER_PEER_ARMED=1 the peer
// answers on its own: the thread queues the answer to the next request on the peer (ninfer_peer_arm), whose kernels
// wait for it, compute it and write done; the thread then counts it and queues the next, and answers itself only the
// requests the peer leaves to it (an expert it does not hold, a call wider than its kernels' grids). The counters of a
// request the peer answered are counted after its answer.
//
// The wide entry (wide_submit / wide_join) has a thread of its own, woken by a condition variable: it waits for the
// primary's split of the layer (an event), copies the packed columns to pinned memory, calls
// ninfer_peer_compute_wide and copies the sums back on two streams of the primary. Calls in flight (Options::wide_depth)
// wait in slots taken in turn, each with its own sums, split event and landing event. A mutex keeps the two threads'
// library calls apart (the library takes one thread at a time); they never overlap in practice (a wide prefill call
// and a verification or decode round do not share a layer call).

#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/peer_experts_abi.h"
#include "ops/offloaded_sparse_moe/peer/peer_wide.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#    include <dlfcn.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

namespace ninfer::ops::offloaded_moe {
namespace {

std::atomic<std::uint64_t> g_process_experts{0};      // PeerMissService::process_served_experts
std::atomic<std::uint64_t> g_process_wide_columns{0}; // PeerMissService::process_wide_columns
std::atomic<std::int32_t> g_process_widest{0};         // PeerMissService::process_widest_wide_call
std::atomic<std::uint64_t> g_process_resident_pairs{0}; // PeerMissService::process_resident_pairs

constexpr std::uint64_t kPeerReserveBytes = 1024ULL << 20; // left free on the peer by the default budget

void cuda_require(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("peer miss service ") + what + ": " + cudaGetErrorString(error));
    }
}

void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// A device's UUID as nvidia-smi prints it.
std::string uuid_text(const cudaUUID_t& uuid) {
    char text[48];
    const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
    std::snprintf(text, sizeof(text), "gpu-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0],
                  b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return text;
}

struct Device {
    int ordinal = -1;
    std::string name;
};

// PeerMissService::Options::device among the process's CUDA devices.
Device find_device(const std::string& wanted, int primary) {
    if (wanted.empty()) { throw std::invalid_argument("peer miss service: no peer device is named"); }
    int count = 0;
    cuda_require(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    std::vector<Device> devices;
    std::vector<std::string> uuids;
    std::string listed;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp properties{};
        cuda_require(cudaGetDeviceProperties(&properties, i), "cudaGetDeviceProperties");
        devices.push_back({i, properties.name});
        uuids.push_back(uuid_text(properties.uuid));
        listed += (i == 0 ? "" : ", ") + std::to_string(i) + ": " + properties.name;
    }
    const std::string want = lower(wanted);
    std::vector<int> found;
    if (want.find_first_not_of("0123456789") == std::string::npos) {
        // An ordinal past the int range names no device either.
        const int ordinal = want.size() <= 4 ? std::stoi(want) : count;
        if (ordinal < count) { found.push_back(ordinal); }
    } else {
        for (int i = 0; i < count; ++i) {
            const auto at = static_cast<std::size_t>(i);
            if (uuids[at] == want || uuids[at] == "gpu-" + want) { found.push_back(i); }
        }
        if (found.empty()) {
            for (int i = 0; i < count; ++i) {
                if (lower(devices[static_cast<std::size_t>(i)].name).find(want) != std::string::npos) { found.push_back(i); }
            }
        }
    }
    if (found.size() != 1) {
        throw std::invalid_argument("peer miss service: \"" + wanted + "\" names " +
                                    (found.empty() ? "no CUDA device" : "more than one CUDA device") + " (" + listed + ")");
    }
    if (found.front() == primary) {
        throw std::invalid_argument("peer miss service: \"" + wanted + "\" is the device the model runs on (" +
                                    listed + "); the peer is another one");
    }
    return devices[static_cast<std::size_t>(found.front())];
}

// The peer library's thirteen functions. The handle is closed when the last user of the functions is gone.
struct Library {
    void* handle                                                      = nullptr;
    int (*open)(const NinferPeerConfig*, NinferPeer**)                = nullptr;
    int (*compute)(NinferPeer*, const NinferPeerCall*)                = nullptr;
    int (*compute_wide)(NinferPeer*, const NinferPeerWideCall*)       = nullptr;
    int (*records)(const NinferPeer*, std::uint64_t*, std::uint64_t*) = nullptr;
    int (*primary)(NinferPeer*, const std::int32_t*, std::int32_t)    = nullptr;
    int (*narrow_timing)(NinferPeer*, int, std::uint64_t*, std::uint64_t*) = nullptr;
    int (*narrow_profile)(const NinferPeer*, std::uint64_t*, std::uint64_t*) = nullptr;
    int (*channel)(NinferPeer*, const NinferPeerChannel*)              = nullptr;
    int (*arm)(NinferPeer*, std::uint32_t, const volatile std::uint64_t**) = nullptr;
    int (*armed_end)(NinferPeer*, NinferPeerArmed*)                    = nullptr;
    int (*disarm)(NinferPeer*, NinferPeerArmed*)                       = nullptr;
    int (*close)(NinferPeer*)                                         = nullptr;
    const char* (*error)(const NinferPeer*)                           = nullptr;

    Library()                          = default;
    Library(const Library&)            = delete;
    Library& operator=(const Library&) = delete;
    ~Library() {
#if !defined(_WIN32)
        if (handle != nullptr) { (void)dlclose(handle); }
#endif
    }

    void load(const std::string& path) {
#if defined(_WIN32)
        throw std::runtime_error("peer miss service: the peer library (" + path + ") is not built on Windows");
#else
        if (path.empty()) { throw std::invalid_argument("peer miss service: no peer library is named"); }
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            const char* why = dlerror();
            throw std::runtime_error("peer miss service: cannot open the peer library " + path + ": " +
                                     (why != nullptr ? why : "unknown error"));
        }
        const auto symbol = [&](const char* name) {
            void* address = dlsym(handle, name);
            if (address == nullptr) {
                throw std::runtime_error("peer miss service: " + path + " does not export " + name +
                                         " (not a libninfer_peer_experts.so of this build's interface version)");
            }
            return address;
        };
        open         = reinterpret_cast<decltype(open)>(symbol("ninfer_peer_open"));
        compute      = reinterpret_cast<decltype(compute)>(symbol("ninfer_peer_compute"));
        compute_wide = reinterpret_cast<decltype(compute_wide)>(symbol("ninfer_peer_compute_wide"));
        records      = reinterpret_cast<decltype(records)>(symbol("ninfer_peer_records"));
        primary      = reinterpret_cast<decltype(primary)>(symbol("ninfer_peer_primary"));
        narrow_timing = reinterpret_cast<decltype(narrow_timing)>(symbol("ninfer_peer_narrow_timing"));
        narrow_profile = reinterpret_cast<decltype(narrow_profile)>(symbol("ninfer_peer_narrow_profile"));
        channel      = reinterpret_cast<decltype(channel)>(symbol("ninfer_peer_channel"));
        arm          = reinterpret_cast<decltype(arm)>(symbol("ninfer_peer_arm"));
        armed_end    = reinterpret_cast<decltype(armed_end)>(symbol("ninfer_peer_armed_end"));
        disarm       = reinterpret_cast<decltype(disarm)>(symbol("ninfer_peer_disarm"));
        close        = reinterpret_cast<decltype(close)>(symbol("ninfer_peer_close"));
        error        = reinterpret_cast<decltype(error)>(symbol("ninfer_peer_error"));
#endif
    }
};

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The primary current on the calling thread for a scope, the previous device back after it. The library's callbacks
// run inside its call with the peer current: the library and the engine share one CUDA runtime (libcudart.so), so the
// current device is the thread's, and a copy issued there into the exchange, VMM memory mapped for the primary alone
// (the expert frame pool the wide arena is lent from), fails with an invalid argument.
class PrimaryScope {
public:
    explicit PrimaryScope(int primary) {
        cuda_require(cudaGetDevice(&previous_), "cudaGetDevice");
        cuda_require(cudaSetDevice(primary), "cudaSetDevice (the primary)");
    }
    ~PrimaryScope() { (void)cudaSetDevice(previous_); }
    PrimaryScope(const PrimaryScope&)            = delete;
    PrimaryScope& operator=(const PrimaryScope&) = delete;

private:
    int previous_ = 0;
};

// The wide entry's state: a submitted call is taken by the wide thread (Running), which ends it Done (or Idle when it
// was abandoned); wide_join takes Done back to Idle. Failed is final.
enum class WideState : std::uint8_t { Idle, Submitted, Running, Done, Failed };

} // namespace

struct PeerMissService::Impl {
    std::vector<Layer> layers;
    Options options;
    Device device;
    int primary = 0;
    Library library;                    // closed after ~Impl has closed `peer`
    NinferPeer* peer         = nullptr;
    MissRequest* request     = nullptr; // mapped
    std::uint16_t* x         = nullptr; // mapped BF16 [H, max_columns]
    std::uint16_t* y         = nullptr; // mapped BF16 [H, max_jobs * kMaxColumns]
    std::uint32_t* done      = nullptr; // mapped
    std::uint32_t* heartbeat = nullptr; // mapped, beside done; incremented atomically (see beat())
    std::uint32_t* sequence  = nullptr; // device (the primary)
    std::atomic<bool> stop{false};
    // NINFER_PEER_ARMED=1 (read at construction): the narrow requests are answered by the peer's own kernels, queued
    // ahead of each request (ninfer_peer_arm); the service thread only takes the ends and the requests left to it.
    bool armed = false;
    // When the call that is inside the library started (steady clock, ns); 0 while none is.
    std::atomic<std::int64_t> call_started{0};
    std::atomic<std::uint64_t> served{0}, experts{0};
    std::atomic<std::uint64_t> narrow_distinct{0}, narrow_loaded{0}, narrow_evicted{0}, narrow_busy_ns{0}; // NarrowStats
    std::atomic<std::uint64_t> narrow_host_ns{0}, narrow_device_ns{0}; // set_timed: the library's sums
    // set_timed with NINFER_PEER_NARROW_PROFILE: the library's stage split (ninfer_peer_narrow_profile).
    std::atomic<std::uint64_t> profile_calls{0};
    std::array<std::atomic<std::uint64_t>, 5> profile_ns{};
    std::atomic<bool> timed{false};
    // set_timed: the narrow calls' shapes (NarrowStats::Shape), counted on the service thread.
    std::array<std::atomic<std::uint64_t>, PeerMissService::kExpertBuckets> experts_per_call{};
    std::array<std::atomic<std::uint64_t>, PeerMissService::kColumnBuckets> columns_per_expert{};
    std::atomic<std::uint64_t> shape_entries{0}, shape_columns{0};

    // A request's shape: its experts, each expert's columns (its consecutive slots together), its entries and the x
    // columns it reads (the request's columns are compacted: 0 .. the largest + 1). `column`: [count][kMaxColumns].
    void count_shape(const std::int32_t* expert, const std::int32_t* ncols, const std::int32_t* column, int count,
                     std::uint64_t distinct) {
        experts_per_call[PeerMissService::expert_bucket(distinct)].fetch_add(1, std::memory_order_relaxed);
        std::uint64_t entries = 0;
        std::int32_t widest   = 0, columns = 0;
        for (int j = 0; j < count; ++j) {
            entries += static_cast<std::uint64_t>(ncols[j]);
            widest = j > 0 && expert[j] == expert[j - 1] ? widest + ncols[j] : ncols[j];
            if (j + 1 == count || expert[j + 1] != expert[j]) {
                columns_per_expert[PeerMissService::column_bucket(widest)].fetch_add(1, std::memory_order_relaxed);
            }
            for (int c = 0; c < ncols[j]; ++c) {
                columns = std::max(columns, column[static_cast<std::size_t>(j) * kMaxColumns + static_cast<std::size_t>(c)] + 1);
            }
        }
        shape_entries.fetch_add(entries, std::memory_order_relaxed);
        shape_columns.fetch_add(static_cast<std::uint64_t>(columns), std::memory_order_relaxed);
    }
    mutable std::mutex failure_mutex;
    std::string failure;
    std::mutex library_mutex; // one library call at a time: the miss thread's or the wide thread's

    // The wide entry (Options::wide_columns > 0). Pinned: the packed x [H, wide_columns], ids and weights [top_k,
    // wide_columns], the column count and each slot's sums; on the primary: a stream for the copies out, one for the
    // copies back and one per piece copied out.
    void* wide_pinned            = nullptr;
    std::uint16_t* wide_x        = nullptr;
    std::int32_t* wide_ids       = nullptr;
    float* wide_weights          = nullptr;
    std::int32_t* wide_count     = nullptr;
    cudaStream_t wide_down       = nullptr;
    cudaStream_t wide_up         = nullptr;
    cudaStream_t wide_fetch      = nullptr; // records fetched from the primary's frames
    std::vector<cudaEvent_t> wide_pieces;
    cudaEvent_t wide_routes = nullptr; // the running call's ids and weights copied out
    // Timing (WideStats::out_ns): each piece's copy out starts at out_start[q] and ends at wide_pieces[q].
    std::vector<cudaEvent_t> out_start;
    std::vector<std::int32_t> piece_ends; // the running call's pieces (peer_wide::piece_end), the library's too
    // A call in flight, in one of Options::wide_depth slots taken in turn: wide_submit fills wide_slots[wide_next],
    // the wide thread serves them from wide_serve_at, wide_join takes them from wide_head. Each slot has the call's
    // sums [H, wide_columns] (pinned), the event of its split (`ready`) and of its last copy back (`landed`), and its
    // copies back's timing pairs (WideStats::back_ns: the k-th runs from back_start[k] to back_end[k]; back_pending of
    // them are not read yet).
    struct WideSlot {
        WideState state = WideState::Idle;
        bool abandoned  = false;
        WideCall call;                          // its candidates and frame table in the two vectors below
        std::vector<std::int32_t> candidates;
        std::vector<std::int32_t> frames;
        std::int64_t submitted_ns = 0; // steady clock
        std::uint16_t* y   = nullptr;
        cudaEvent_t ready  = nullptr;
        cudaEvent_t landed = nullptr;
        std::vector<cudaEvent_t> back_start, back_end;
        int back_pending = 0;
    };
    std::mutex wide_mutex; // guards the fields below; wide_cv signals their changes
    std::condition_variable wide_cv;
    std::vector<WideSlot> wide_slots;
    int wide_next = 0, wide_head = 0, wide_serve_at = 0;
    int wide_running         = -1; // the slot the wide thread is computing (its callbacks' call)
    int back_count           = 0;  // the running call's copies back so far
    std::int32_t wide_copied = 0;  // the running call's columns whose sums are copied back so far
    std::string wide_error;        // a callback's failure, raised once the library returns
    std::atomic<std::uint64_t> wide_served{0};
    // WideStats: the counters (under wide_mutex), the time the last call's sums were done (steady clock, ns; 0: none
    // since wide_mark), and wide_join's two pairs of timing events on the primary's stream (the end of the work
    // enqueued before the join, the stream's resumption), read two joins later.
    WideStats stats;
    std::int64_t last_sums_ns = 0;
    std::array<cudaEvent_t, 2> local_done{}, resumed{};
    std::array<bool, 2> timing_pending{};
    int timing_slot = 0;

    std::thread thread, pulse_thread, wide_thread;

    // Owns every resource, so a constructor that throws part-way releases what it allocated; a constructed service
    // stops and joins its threads before anything is freed.
    ~Impl() {
        stop.store(true, std::memory_order_release);
        {
            const std::lock_guard<std::mutex> lock(wide_mutex);
            wide_cv.notify_all();
        }
        if (thread.joinable()) { thread.join(); }
        if (pulse_thread.joinable()) { pulse_thread.join(); }
        if (wide_thread.joinable()) { wide_thread.join(); }
        if (peer != nullptr) { (void)library.close(peer); }
        for (cudaStream_t s : {wide_down, wide_up, wide_fetch}) {
            if (s != nullptr) { (void)cudaStreamSynchronize(s); }
        }
        for (const auto* events : {&wide_pieces, &out_start}) {
            for (cudaEvent_t event : *events) { (void)cudaEventDestroy(event); }
        }
        for (const WideSlot& slot : wide_slots) {
            for (const auto* events : {&slot.back_start, &slot.back_end}) {
                for (cudaEvent_t event : *events) { (void)cudaEventDestroy(event); }
            }
            for (cudaEvent_t event : {slot.ready, slot.landed}) {
                if (event != nullptr) { (void)cudaEventDestroy(event); }
            }
        }
        for (cudaEvent_t event : {wide_routes, local_done[0], local_done[1], resumed[0], resumed[1]}) {
            if (event != nullptr) { (void)cudaEventDestroy(event); }
        }
        for (cudaStream_t s : {wide_down, wide_up, wide_fetch}) {
            if (s != nullptr) { (void)cudaStreamDestroy(s); }
        }
        if (wide_pinned != nullptr) { cudaFreeHost(wide_pinned); }
        if (sequence != nullptr) { cudaFree(sequence); }
        for (void* p : {static_cast<void*>(done), static_cast<void*>(y), static_cast<void*>(x),
                        static_cast<void*>(request)}) {
            if (p != nullptr) { cudaFreeHost(p); }
        }
    }

    void beat() const { std::atomic_ref<std::uint32_t>(*heartbeat).fetch_add(1, std::memory_order_relaxed); }

    void record_failure(std::string what) noexcept {
        try {
            const std::lock_guard<std::mutex> lock(failure_mutex);
            if (failure.empty()) { failure = what.empty() ? std::string("unknown exception") : std::move(what); }
        } catch (...) {}
    }

    std::string failure_text() const {
        const std::lock_guard<std::mutex> lock(failure_mutex);
        return failure;
    }

    // The host address of `expert`'s record in `layer`: its slot (partial RAM residency) or its place in the bank;
    // null for an expert with no RAM copy (held in the primary's VRAM alone).
    const std::uint8_t* ram_copy(const Layer& layer, std::int32_t expert) const {
        // A slot entry is an atomic its owner publishes with a release store (CpuMissService::Layer).
        return layer.slots != nullptr
                   ? std::atomic_ref<const std::uint8_t*>(const_cast<const std::uint8_t*&>(layer.slots[expert]))
                         .load(std::memory_order_acquire)
                   : layer.records + static_cast<std::uint64_t>(expert) * layer.record_stride;
    }
    const std::uint8_t* record_of(const Layer& layer, std::int32_t expert) const {
        const std::uint8_t* record = ram_copy(layer, expert);
        if (record == nullptr) { throw std::runtime_error("peer miss request names an expert with no RAM copy"); }
        return record;
    }

    // The heartbeat of a call that is inside the library, where the service thread cannot beat: it changes every
    // 2 ms for at most kPeerCallLimitNs of one call.
    void pulse() const {
        while (!stop.load(std::memory_order_acquire)) {
            const std::int64_t started = call_started.load(std::memory_order_acquire);
            if (started != 0 && now_ns() - started < static_cast<std::int64_t>(kPeerCallLimitNs)) { beat(); }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    // A library call's result: nonzero is a refusal, with the library's reason.
    void library_ok(int result, const char* what) const {
        if (result != 0) {
            const char* why = library.error(peer);
            throw std::runtime_error(std::string("the peer library refused ") + what + ": " + (why != nullptr ? why : "unknown error"));
        }
    }

    // The library's narrow times with set_timed (under library_mutex), and its stage split (NINFER_PEER_NARROW_PROFILE).
    void read_narrow_times() {
        if (!timed.load(std::memory_order_relaxed)) { return; }
        std::uint64_t host = 0, device = 0;
        if (library.narrow_timing(peer, 1, &host, &device) == 0) {
            narrow_host_ns.store(host, std::memory_order_relaxed);
            narrow_device_ns.store(device, std::memory_order_relaxed);
        }
        std::uint64_t calls = 0;
        std::array<std::uint64_t, 5> ns{};
        if (library.narrow_profile(peer, &calls, ns.data()) == 0) {
            profile_calls.store(calls, std::memory_order_relaxed);
            for (std::size_t k = 0; k < ns.size(); ++k) { profile_ns[k].store(ns[k], std::memory_order_relaxed); }
        }
    }

    // An answered request's counters. A job wider than kMaxColumns takes consecutive slots of one expert: one expert,
    // counted once.
    void count_answer(const std::int32_t* expert, const std::int32_t* ncols, const std::int32_t* column, int count,
                      std::uint64_t loaded, std::uint64_t evicted, std::int64_t busy) {
        std::uint64_t distinct = 0;
        for (int j = 0; j < count; ++j) { distinct += j == 0 || expert[j] != expert[j - 1] ? 1U : 0U; }
        narrow_distinct.fetch_add(distinct, std::memory_order_relaxed);
        if (timed.load(std::memory_order_relaxed)) { count_shape(expert, ncols, column, count, distinct); }
        narrow_loaded.fetch_add(loaded, std::memory_order_relaxed);
        narrow_evicted.fetch_add(evicted, std::memory_order_relaxed);
        narrow_busy_ns.fetch_add(static_cast<std::uint64_t>(busy), std::memory_order_relaxed);
        served.fetch_add(1, std::memory_order_relaxed);
        experts.fetch_add(static_cast<std::uint64_t>(count), std::memory_order_relaxed);
        g_process_experts.fetch_add(static_cast<std::uint64_t>(count), std::memory_order_relaxed);
    }

    // The request in the channel, answered on the host's side: ninfer_peer_compute, then its sequence to done.
    void answer_on_host(std::uint32_t current, std::vector<const std::uint8_t*>& records) {
        const MissRequest& r = *request;
        if (r.layer < 0 || r.layer >= static_cast<std::int32_t>(layers.size())) {
            throw std::runtime_error("peer miss request names a layer the model does not have");
        }
        const Layer& layer = layers[static_cast<std::size_t>(r.layer)];
        const int count    = r.jobs;
        if (count < 0 || count > options.max_jobs) { throw std::runtime_error("peer miss request has too many jobs"); }
        for (int j = 0; j < count; ++j) {
            if (r.expert[j] < 0 || r.expert[j] >= options.experts) {
                throw std::runtime_error("peer miss request names an expert the layer does not have");
            }
            records[static_cast<std::size_t>(j)] = record_of(layer, r.expert[j]);
        }
        NinferPeerCall call{};
        call.layer  = r.layer;
        call.jobs   = count;
        call.expert = r.expert;
        call.ncols  = r.ncols;
        call.column = r.column;
        call.record = records.data();
        call.x      = x;
        call.y      = y;
        int result  = 0;
        std::uint64_t loaded_before = 0, evicted_before = 0, loaded = 0, evicted = 0;
        std::int64_t busy = 0;
        {
            const std::lock_guard<std::mutex> lock(library_mutex);
            (void)library.records(peer, &loaded_before, &evicted_before);
            const std::int64_t began = now_ns();
            call_started.store(began, std::memory_order_release);
            result = library.compute(peer, &call);
            call_started.store(0, std::memory_order_release);
            busy = now_ns() - began;
            if (library.records(peer, &loaded, &evicted) != 0) { loaded = loaded_before, evicted = evicted_before; }
            read_narrow_times();
        }
        library_ok(result, "a request");
        // Counted before the answer: a caller that has seen `done` reads counters that include this request.
        count_answer(r.expert, r.ncols, &r.column[0][0], count, loaded - loaded_before, evicted - evicted_before, busy);
        std::atomic_thread_fence(std::memory_order_release);
        *reinterpret_cast<volatile std::uint32_t*>(done) = current;
    }

    void serve() {
        // NINFER_PEER_ARMED: the state word of the answer queued on the peer (null: none queued).
        const volatile std::uint64_t* armed_state = nullptr;
        try {
            beat();
            std::vector<const std::uint8_t*> records(static_cast<std::size_t>(options.max_jobs));
            auto* volatile_sequence = reinterpret_cast<volatile std::uint32_t*>(&request->sequence);
            // 0 at construction, and not read here: a call may already have published request 1 (see the CPU
            // service's serve()).
            std::uint32_t seen  = 0;
            auto last           = std::chrono::steady_clock::now();
            std::uint32_t polls = 0;
            while (!stop.load(std::memory_order_acquire)) {
                if (armed && armed_state == nullptr) {
                    const std::lock_guard<std::mutex> lock(library_mutex);
                    library_ok(library.arm(peer, seen, &armed_state), "to queue an answer");
                }
                const std::uint32_t current = armed ? 0U : *volatile_sequence;
                beat();
                if (armed ? *armed_state == 0 : current == seen) {
                    relax();
                    // Spin while decoding; after 20 ms without a request, poll every 50 us.
                    if (++polls % 4096 == 0 && std::chrono::steady_clock::now() - last > std::chrono::milliseconds(20)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                std::uint32_t taken = current;
                bool answered       = false;
                if (armed) {
                    // The queued answer ended: answered on the peer (its counters now, after the answer), left to
                    // the host, or cancelled by a wide call (queued again).
                    NinferPeerArmed ended{};
                    {
                        const std::lock_guard<std::mutex> lock(library_mutex);
                        library_ok(library.armed_end(peer, &ended), "an answer");
                        read_narrow_times();
                    }
                    armed_state = nullptr;
                    if (ended.outcome == NINFER_PEER_ARMED_CANCELLED) { continue; }
                    taken    = ended.sequence;
                    answered = ended.outcome == NINFER_PEER_ARMED_ANSWERED;
                    if (answered) { count_answer(ended.expert, ended.ncols, ended.column, ended.jobs, 0, 0, 0); }
                }
                seen = taken;
                // Not answered on the peer: the request is still in the channel, its caller waiting.
                if (!answered) { answer_on_host(taken, records); }
                last  = std::chrono::steady_clock::now();
                polls = 0;
            }
            if (armed_state != nullptr) { // stopping: nothing may wait on the peer's stream for a request
                const std::lock_guard<std::mutex> lock(library_mutex);
                library_ok(library.disarm(peer, nullptr), "to cancel the queued answer");
            }
        } catch (const std::exception& error) {
            // A failed service never answers: the device wait ends after its timeout, and failure() says why.
            call_started.store(0, std::memory_order_release);
            record_failure(error.what());
        } catch (...) {
            call_started.store(0, std::memory_order_release);
            record_failure("unknown exception");
        }
    }

    // ---------------------------------------------------------------------------------------- the wide entry

    int piece_columns() const noexcept { return std::min(options.wide_piece, options.wide_columns); }

    // NinferPeerWideCall::ready: the copy out of every piece up to `end` is done (they run in order on one stream; the
    // library's pieces are the service's, peer_wide::piece_end).
    static int wide_ready_columns(void* context, std::int32_t end) {
        auto& s = *static_cast<Impl*>(context);
        try {
            const PrimaryScope primary(s.primary);
            const auto at = std::lower_bound(s.piece_ends.begin(), s.piece_ends.end(), end);
            if (at == s.piece_ends.end()) { throw std::runtime_error("a wide call's piece ends past its columns"); }
            const auto piece = static_cast<std::size_t>(at - s.piece_ends.begin());
            cuda_require(cudaEventSynchronize(s.wide_pieces.at(piece)), "waiting for a wide piece's copy");
            return 0;
        } catch (const std::exception& error) {
            const std::lock_guard<std::mutex> lock(s.wide_mutex);
            if (s.wide_error.empty()) { s.wide_error = error.what(); }
        }
        return 1;
    }

    // NinferPeerWideCall::routed: the routing of every packed column is in pinned memory (run_wide copies it before
    // the columns).
    static int wide_routed(void* context) {
        auto& s = *static_cast<Impl*>(context);
        try {
            const PrimaryScope primary(s.primary);
            cuda_require(cudaEventSynchronize(s.wide_routes), "waiting for a wide call's routing");
            return 0;
        } catch (const std::exception& error) {
            const std::lock_guard<std::mutex> lock(s.wide_mutex);
            if (s.wide_error.empty()) { s.wide_error = error.what(); }
        }
        return 1;
    }

    // NinferPeerWideCall::written: columns [wide_copied, end) of the sums go back into the exchange, with the primary
    // current (PrimaryScope). The library calls it only after ready() of a later end, so the copies out of these
    // columns are done: the sums never overwrite columns still being read. Nothing goes back into an abandoned call's
    // exchange (the caller may reuse it).
    static void wide_written_columns(void* context, std::int32_t end) {
        auto& s = *static_cast<Impl*>(context);
        const std::lock_guard<std::mutex> lock(s.wide_mutex);
        WideSlot& slot = s.running();
        if (slot.abandoned || end <= s.wide_copied) { return; }
        const std::size_t column = static_cast<std::size_t>(s.options.shape.hidden);
        const std::size_t from   = static_cast<std::size_t>(s.wide_copied) * column;
        const std::size_t count  = static_cast<std::size_t>(end - s.wide_copied) * column;
        try {
            const PrimaryScope primary(s.primary);
            const auto k = static_cast<std::size_t>(s.back_count++);
            cuda_require(cudaEventRecord(slot.back_start.at(k), s.wide_up), "cudaEventRecord");
            cuda_require(cudaMemcpyAsync(static_cast<std::uint16_t*>(slot.call.exchange.data) + from, slot.y + from,
                                         count * 2, cudaMemcpyHostToDevice, s.wide_up),
                         "copying a wide piece's sums back");
            cuda_require(cudaEventRecord(slot.back_end.at(k), s.wide_up), "cudaEventRecord");
        } catch (const std::exception& error) {
            if (s.wide_error.empty()) { s.wide_error = error.what(); }
        }
        s.wide_copied = end;
    }

    // NinferPeerWideCall::fetch: an expert with no RAM copy, read from its frame on the primary (the call's frame
    // table) into the library's staging buffer, with the primary current. A synchronous copy on a stream of its own.
    static int wide_fetch_record(void* context, std::int32_t expert, void* destination, std::uint64_t bytes) {
        auto& s = *static_cast<Impl*>(context);
        try {
            // The running slot is the wide thread's own until the call ends (the library calls back on that thread).
            const WideSlot& slot = s.running();
            if (expert < 0 || static_cast<std::size_t>(expert) >= slot.frames.size() ||
                slot.frames[static_cast<std::size_t>(expert)] < 0 || slot.call.frame_base == nullptr) {
                throw std::runtime_error("a wide call names an expert with no RAM copy and no frame on the primary");
            }
            const PrimaryScope primary(s.primary);
            const std::uint8_t* frame =
                slot.call.frame_base +
                static_cast<std::uint64_t>(slot.frames[static_cast<std::size_t>(expert)]) * slot.call.frame_stride;
            cuda_require(cudaMemcpyAsync(destination, frame, bytes, cudaMemcpyDeviceToHost, s.wide_fetch),
                         "fetching a record from the primary");
            cuda_require(cudaStreamSynchronize(s.wide_fetch), "fetching a record from the primary");
            const std::lock_guard<std::mutex> lock(s.wide_mutex);
            ++s.stats.fetched;
            return 0;
        } catch (const std::exception& error) {
            const std::lock_guard<std::mutex> lock(s.wide_mutex);
            if (s.wide_error.empty()) { s.wide_error = error.what(); }
        }
        return 1;
    }

    // The slot of the call the wide thread is computing.
    WideSlot& running() { return wide_slots.at(static_cast<std::size_t>(wide_running)); }

    // A slot's last call's copies back, on the primary's clock (WideStats::back_ns), once done (waiting for them).
    // Called with wide_mutex held.
    void harvest_back(WideSlot& slot) {
        for (int k = 0; k < slot.back_pending; ++k) {
            const auto at = static_cast<std::size_t>(k);
            cuda_require(cudaEventSynchronize(slot.back_end[at]), "a wide copy back's timing event");
            float ms = 0.0F;
            cuda_require(cudaEventElapsedTime(&ms, slot.back_start[at], slot.back_end[at]), "a wide copy back's timing");
            stats.back_ns += static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
        }
        slot.back_pending = 0;
    }

    // One submitted call, on the wide thread (the primary current), in `slot`; it could start at `taken`.
    void run_wide(WideSlot& slot, std::int64_t taken) {
        const WideCall& c = slot.call;
        cuda_require(cudaEventSynchronize(slot.ready), "waiting for the primary's split of a wide call");
        const std::int64_t split_done = now_ns();
        {
            // The slot's previous call's copies back are done (the primary's stream waited for them before this
            // split): its sums can be written over. Its landing event says so without the timing pairs.
            cuda_require(cudaEventSynchronize(slot.landed), "the previous call's copies back");
            const std::lock_guard<std::mutex> lock(wide_mutex);
            stats.split_wait_ns += static_cast<std::uint64_t>(split_done - taken);
            harvest_back(slot);
            back_count = 0;
        }
        cuda_require(cudaMemcpyAsync(wide_count, c.split.count, sizeof(std::int32_t), cudaMemcpyDeviceToHost, wide_down),
                     "reading a wide call's column count");
        cuda_require(cudaStreamSynchronize(wide_down), "reading a wide call's column count");
        const std::int32_t n = *wide_count;
        if (n < 0 || n > c.exchange.ne[1]) { throw std::runtime_error("a wide call's packed column count is out of range"); }
        if (n > 0) {
            const Layer& layer = layers[static_cast<std::size_t>(c.layer)];
            // Null for a candidate without a RAM copy: the library fetches it from the primary if it must load it.
            std::vector<const std::uint8_t*> records;
            records.reserve(slot.candidates.size());
            for (const std::int32_t e : slot.candidates) {
                const std::uint8_t* record = ram_copy(layer, e);
                if (record == nullptr && (static_cast<std::size_t>(e) >= slot.frames.size() ||
                                          slot.frames[static_cast<std::size_t>(e)] < 0)) {
                    throw std::runtime_error("a wide call names an expert with no RAM copy and no frame on the primary");
                }
                records.push_back(record);
            }
            // The routing of every packed column out first (its event marks it in pinned memory: the library reads it
            // whole and loads the call's records ahead of the pieces), then the packed columns, a piece at a time,
            // each piece's event marking it. The first piece's copy-out time counts the routing's.
            const std::size_t H = static_cast<std::size_t>(options.shape.hidden);
            const std::size_t K = static_cast<std::size_t>(c.top_k);
            const auto columns  = static_cast<std::size_t>(n);
            cuda_require(cudaEventRecord(out_start[0], wide_down), "cudaEventRecord");
            cuda_require(cudaMemcpyAsync(wide_ids, c.split.ids, columns * K * 4, cudaMemcpyDeviceToHost, wide_down),
                         "copying a wide call's ids out");
            cuda_require(cudaMemcpyAsync(wide_weights, c.split.weights, columns * K * 4, cudaMemcpyDeviceToHost, wide_down),
                         "copying a wide call's weights out");
            cuda_require(cudaEventRecord(wide_routes, wide_down), "cudaEventRecord");
            const std::int32_t piece = piece_columns();
            std::int32_t pieces = 0;
            piece_ends.clear();
            for (std::int32_t a = 0, q = 0; a < n; a = piece_ends.back(), ++q, ++pieces) {
                piece_ends.push_back(peer_wide::piece_end(a, n, piece));
                const std::size_t first = static_cast<std::size_t>(a), count = static_cast<std::size_t>(piece_ends.back() - a);
                if (q > 0) { cuda_require(cudaEventRecord(out_start[static_cast<std::size_t>(q)], wide_down), "cudaEventRecord"); }
                cuda_require(cudaMemcpyAsync(wide_x + first * H, static_cast<const std::uint16_t*>(c.exchange.data) + first * H,
                                             count * H * 2, cudaMemcpyDeviceToHost, wide_down),
                             "copying a wide piece's x out");
                cuda_require(cudaEventRecord(wide_pieces[static_cast<std::size_t>(q)], wide_down), "cudaEventRecord");
            }
            NinferPeerWideCall call{};
            call.layer      = c.layer;
            call.columns    = n;
            call.top_k      = c.top_k;
            call.candidates = static_cast<std::int32_t>(slot.candidates.size());
            call.candidate  = slot.candidates.data();
            call.record     = records.data();
            call.x          = wide_x;
            call.ids        = wide_ids;
            call.weights    = wide_weights;
            call.y          = slot.y;
            call.context    = this;
            call.ready      = &Impl::wide_ready_columns;
            call.written    = &Impl::wide_written_columns;
            call.fetch      = &Impl::wide_fetch_record;
            call.routed     = options.wide_routed ? &Impl::wide_routed : nullptr;
            NinferPeerWideTimes times{};
            call.times      = &times;
            int result      = 0;
            {
                const std::lock_guard<std::mutex> lock(library_mutex);
                result = library.compute_wide(peer, &call);
            }
            std::string error;
            {
                const std::lock_guard<std::mutex> lock(wide_mutex);
                error = wide_error;
            }
            if (!error.empty()) { throw std::runtime_error(error); }
            if (result != 0) {
                const char* why = library.error(peer);
                throw std::runtime_error(std::string("the peer library refused a wide call: ") +
                                         (why != nullptr ? why : "unknown error"));
            }
            wide_served.fetch_add(static_cast<std::uint64_t>(n), std::memory_order_relaxed);
            g_process_wide_columns.fetch_add(static_cast<std::uint64_t>(n), std::memory_order_relaxed);
            std::int32_t widest = g_process_widest.load(std::memory_order_relaxed);
            while (n > widest && !g_process_widest.compare_exchange_weak(widest, n, std::memory_order_relaxed)) {}
            // The pairs the peer computed, and of them those on experts the call's table holds on the primary.
            std::uint64_t pairs = 0, resident = 0;
            for (std::size_t e = 0; e < static_cast<std::size_t>(n) * K; ++e) {
                const std::int32_t id = wide_ids[e];
                if (id < 0) { continue; }
                ++pairs;
                if (static_cast<std::size_t>(id) < slot.frames.size() && slot.frames[static_cast<std::size_t>(id)] >= 0) {
                    ++resident;
                }
            }
            g_process_resident_pairs.fetch_add(resident, std::memory_order_relaxed);
            // The copies out are done (the library waited for each piece's); the peer's stages it timed.
            double out_ms = 0.0;
            for (std::int32_t q = 0; q < pieces; ++q) {
                float ms = 0.0F;
                cuda_require(cudaEventElapsedTime(&ms, out_start[static_cast<std::size_t>(q)],
                                                  wide_pieces[static_cast<std::size_t>(q)]),
                             "a wide copy out's timing");
                out_ms += static_cast<double>(ms);
            }
            const auto ns = [](double ms) { return static_cast<std::uint64_t>(ms * 1e6); };
            const std::lock_guard<std::mutex> lock(wide_mutex);
            stats.out_ns += ns(out_ms);
            stats.upload_ns += ns(times.upload_ms);
            stats.load_ns += ns(times.load_ms);
            stats.dispatch_ns += ns(times.dispatch_ms);
            stats.experts_ns += ns(times.experts_ms);
            stats.combine_ns += ns(times.combine_ms);
            stats.download_ns += ns(times.download_ms);
            stats.span_ns += ns(times.span_ms);
            stats.loaded += times.loaded;
            stats.evicted += times.evicted;
            slot.back_pending = back_count;
            stats.columns += static_cast<std::uint64_t>(n);
            stats.pairs += pairs;
            stats.resident_pairs += resident;
            stats.bytes_out += static_cast<std::uint64_t>(n) * (H * 2 + K * 8);
            stats.bytes_back += static_cast<std::uint64_t>(n) * H * 2;
        }
        // wide_join's stream waits for this: every copy back is before it on wide_up.
        cuda_require(cudaEventRecord(slot.landed, wide_up), "cudaEventRecord");
        // The sums are in host memory and their copies back enqueued: the peer's part of the call is over.
        const std::lock_guard<std::mutex> lock(wide_mutex);
        const std::int64_t now = now_ns();
        ++stats.calls;
        stats.busy_ns += static_cast<std::uint64_t>(now - split_done);
        last_sums_ns = now;
    }

    // wide_join's timing pair in `slot`, once its events are done (waiting for them when `wait`).
    void harvest_timing(int slot, bool wait) {
        const auto at = static_cast<std::size_t>(slot);
        if (!timing_pending[at]) { return; }
        if (wait) { cuda_require(cudaEventSynchronize(resumed[at]), "a wide call's timing event"); }
        const cudaError_t done = cudaEventQuery(resumed[at]);
        if (done == cudaErrorNotReady) {
            (void)cudaGetLastError(); // not an error: read it later, and leave no code for the next launch's check
            return;
        }
        cuda_require(done, "a wide call's timing event");
        float ms = 0.0F;
        cuda_require(cudaEventElapsedTime(&ms, local_done[at], resumed[at]), "a wide call's timing");
        timing_pending[at] = false;
        const std::lock_guard<std::mutex> lock(wide_mutex);
        stats.primary_idle_ns += static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
    }

    void wide_serve() {
        try {
            // The wide thread's CUDA calls are on the primary; made current once, before any call is pending.
            cuda_require(cudaSetDevice(primary), "cudaSetDevice (the primary)");
        } catch (const std::exception& error) {
            record_failure(error.what());
            const std::lock_guard<std::mutex> lock(wide_mutex);
            for (WideSlot& slot : wide_slots) { slot.state = WideState::Failed; }
            wide_cv.notify_all();
            return;
        }
        std::unique_lock<std::mutex> lock(wide_mutex);
        while (true) {
            wide_cv.wait(lock, [&] {
                return stop.load(std::memory_order_acquire) ||
                       wide_slots[static_cast<std::size_t>(wide_serve_at)].state == WideState::Submitted;
            });
            if (stop.load(std::memory_order_acquire)) { return; }
            const int at   = wide_serve_at;
            WideSlot& slot = wide_slots[static_cast<std::size_t>(at)];
            wide_serve_at  = (at + 1) % static_cast<int>(wide_slots.size());
            if (slot.abandoned) { // given up before it started: nothing to compute
                slot.abandoned = false;
                slot.state     = WideState::Idle;
                wide_cv.notify_all();
                continue;
            }
            if (!failure_text().empty()) { // an earlier call failed: the service computes nothing more
                slot.state = WideState::Failed;
                wide_cv.notify_all();
                continue;
            }
            // The peer's idle time: from the last call's sums to this call's submit when that came later. The call
            // could start at its submit, or at the end of the one before it when it was queued behind that.
            if (last_sums_ns != 0 && slot.submitted_ns > last_sums_ns) {
                stats.idle_ns += static_cast<std::uint64_t>(slot.submitted_ns - last_sums_ns);
            }
            const std::int64_t taken = std::max(slot.submitted_ns, last_sums_ns);
            slot.state   = WideState::Running;
            wide_running = at;
            wide_copied  = 0;
            wide_error.clear();
            lock.unlock();
            std::string failed;
            try {
                run_wide(slot, taken);
            } catch (const std::exception& error) {
                failed = *error.what() != '\0' ? error.what() : "unknown exception";
            } catch (...) {
                failed = "unknown exception";
            }
            if (!failed.empty()) { record_failure("a wide call failed: " + failed); }
            lock.lock();
            wide_running = -1;
            if (!failed.empty()) {
                slot.state = WideState::Failed;
            } else {
                slot.state = slot.abandoned ? WideState::Idle : WideState::Done;
            }
            slot.abandoned = false;
            wide_cv.notify_all();
        }
    }
};

PeerMissService::PeerMissService(std::vector<Layer> layers, Options options) : impl_(std::make_unique<Impl>()) {
    Impl& s   = *impl_;
    s.layers  = std::move(layers);
    s.options = std::move(options);
    Options& o = s.options;
    if (o.max_jobs < 1 || o.max_jobs > kMaxCpuJobs || o.max_columns < 1 || o.max_columns > kMaxCpuCallColumns ||
        o.experts < 1 || s.layers.empty()) {
        throw std::invalid_argument("peer miss service options are out of range");
    }
    const bool wide = o.wide_columns > 0;
    if (o.wide_columns < 0 || (wide && (o.wide_piece < 1 || o.wide_piece > (1 << 16) || o.top_k < 1 ||
                                        o.top_k > NINFER_PEER_MAX_TOP_K || o.wide_depth < 1 || o.wide_depth > 2))) {
        throw std::invalid_argument("peer miss service wide options are out of range");
    }
    std::vector<NinferPeerLayer> peer_layers;
    for (const auto& layer : s.layers) {
        if ((layer.records == nullptr && layer.slots == nullptr) ||
            layer.record_stride < record_geometry(layer.format, o.shape).bytes) {
            throw std::invalid_argument("peer miss service layer is incomplete");
        }
        peer_layers.push_back({layer.record_stride, static_cast<std::uint32_t>(layer.format), o.experts});
    }
    cuda_require(cudaGetDevice(&s.primary), "cudaGetDevice");
    s.device = find_device(o.device, s.primary);
    if (o.vram_bytes == 0) {
        // The peer's free memory, read with the peer current on this thread for the two calls only.
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda_require(cudaSetDevice(s.device.ordinal), "cudaSetDevice (the peer)");
        const cudaError_t read = cudaMemGetInfo(&free_bytes, &total_bytes);
        cuda_require(cudaSetDevice(s.primary), "cudaSetDevice (the primary)");
        cuda_require(read, "cudaMemGetInfo (the peer)");
        // The library's wide buffers come out of the free memory too.
        const std::uint64_t kept =
            kPeerReserveBytes + (wide ? peer_wide::layout(o.shape, o.experts, o.top_k, s.piece_columns()).bytes : 0);
        if (free_bytes <= kept) {
            throw std::runtime_error("peer miss service: " + s.device.name + " has " +
                                     std::to_string(free_bytes >> 20) + " MiB free, not above the " +
                                     std::to_string(kept >> 20) + " MiB kept free");
        }
        o.vram_bytes = free_bytes - kept;
    }
    s.library.load(o.library);

    const auto mapped = [](std::size_t bytes) {
        void* p = nullptr;
        cuda_require(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
        std::memset(p, 0, bytes);
        return p;
    };
    s.request         = static_cast<MissRequest*>(mapped(sizeof(MissRequest)));
    const auto hidden = static_cast<std::size_t>(o.shape.hidden);
    s.x         = static_cast<std::uint16_t*>(mapped(sizeof(std::uint16_t) * hidden * static_cast<std::size_t>(o.max_columns)));
    s.y         = static_cast<std::uint16_t*>(
        mapped(sizeof(std::uint16_t) * hidden * static_cast<std::size_t>(o.max_jobs) * kMaxColumns));
    s.done      = static_cast<std::uint32_t*>(mapped(64));
    s.heartbeat = s.done + 2;
    // The channel's device block: the publish counter, the counters' switch (set_timed) and the counters.
    cuda_require(cudaMalloc(&s.sequence, kChannelDeviceBytes), "cudaMalloc");
    cuda_require(cudaMemset(s.sequence, 0, kChannelDeviceBytes), "cudaMemset");
    if (wide) {
        // Pinned for every context (the peer library's copies read and write it), not mapped: copies only.
        // The packed x, ids, weights and count, then each slot's sums.
        const std::size_t columns = static_cast<std::size_t>(o.wide_columns), k = static_cast<std::size_t>(o.top_k);
        const std::size_t plane = hidden * columns * 2, route = k * columns * 4;
        const auto depth        = static_cast<std::size_t>(o.wide_depth);
        cuda_require(cudaHostAlloc(&s.wide_pinned, (1 + depth) * plane + 2 * route + 64, cudaHostAllocPortable),
                     "cudaHostAlloc of the wide buffers");
        auto* base     = static_cast<std::uint8_t*>(s.wide_pinned);
        s.wide_x       = reinterpret_cast<std::uint16_t*>(base);
        s.wide_ids     = reinterpret_cast<std::int32_t*>(base + plane);
        s.wide_weights = reinterpret_cast<float*>(base + plane + route);
        s.wide_count   = reinterpret_cast<std::int32_t*>(base + plane + 2 * route);
        cuda_require(cudaStreamCreateWithFlags(&s.wide_down, cudaStreamNonBlocking), "cudaStreamCreate");
        cuda_require(cudaStreamCreateWithFlags(&s.wide_up, cudaStreamNonBlocking), "cudaStreamCreate");
        cuda_require(cudaStreamCreateWithFlags(&s.wide_fetch, cudaStreamNonBlocking), "cudaStreamCreate");
        cuda_require(cudaEventCreateWithFlags(&s.wide_routes, cudaEventDisableTiming), "cudaEventCreate");
        for (std::size_t slot = 0; slot < 2; ++slot) { // timing events: WideStats::primary_idle_ns
            cuda_require(cudaEventCreate(&s.local_done[slot]), "cudaEventCreate");
            cuda_require(cudaEventCreate(&s.resumed[slot]), "cudaEventCreate");
        }
        const int pieces = peer_wide::max_pieces(o.wide_columns, s.piece_columns());
        const auto timing = [pieces](std::vector<cudaEvent_t>& events) { // timing: WideStats::out_ns, back_ns
            for (int q = 0; q < pieces; ++q) {
                cudaEvent_t event = nullptr;
                cuda_require(cudaEventCreate(&event), "cudaEventCreate");
                events.push_back(event);
            }
        };
        timing(s.wide_pieces);
        timing(s.out_start);
        s.wide_slots.resize(depth);
        for (std::size_t q = 0; q < depth; ++q) {
            Impl::WideSlot& slot = s.wide_slots[q];
            slot.y = reinterpret_cast<std::uint16_t*>(base + plane + 2 * route + 64 + q * plane);
            cuda_require(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming), "cudaEventCreate");
            cuda_require(cudaEventCreateWithFlags(&slot.landed, cudaEventDisableTiming), "cudaEventCreate");
            timing(slot.back_start);
            timing(slot.back_end);
        }
    }

    NinferPeerConfig config{};
    config.abi_version  = NINFER_PEER_ABI_VERSION;
    config.device       = s.device.ordinal;
    config.hidden       = o.shape.hidden;
    config.intermediate = o.shape.intermediate;
    config.layers       = static_cast<std::int32_t>(peer_layers.size());
    config.max_jobs     = o.max_jobs;
    config.max_columns  = o.max_columns;
    config.layer        = peer_layers.data();
    config.vram_bytes   = o.vram_bytes;
    config.wide_columns = wide ? s.piece_columns() : 0;
    config.wide_top_k   = wide ? o.top_k : 0;
    if (s.library.open(&config, &s.peer) != 0 || s.peer == nullptr) {
        const char* why = s.library.error(nullptr);
        s.peer          = nullptr;
        throw std::runtime_error("peer miss service: " + o.library + " did not open " + s.device.name + ": " +
                                 (why != nullptr ? why : "unknown error"));
    }
    const char* armed = std::getenv("NINFER_PEER_ARMED");
    if (armed != nullptr && std::strcmp(armed, "1") == 0) {
        const NinferPeerChannel channel{&s.request->sequence, &s.request->layer, &s.request->jobs, s.request->expert,
                                        s.request->ncols,     &s.request->column[0][0], s.x,       s.y,
                                        s.done};
        if (s.library.channel(s.peer, &channel) != 0) {
            const char* why = s.library.error(s.peer);
            throw std::runtime_error("peer miss service: NINFER_PEER_ARMED=1, but " + o.library + " cannot answer on " +
                                     s.device.name + ": " + (why != nullptr ? why : "unknown error"));
        }
        s.armed = true;
    }
    s.thread       = std::thread([&s] { s.serve(); });
    s.pulse_thread = std::thread([&s] { s.pulse(); });
    if (wide) { s.wide_thread = std::thread([&s] { s.wide_serve(); }); }
}

PeerMissService::~PeerMissService() = default;

MoeCpuChannel PeerMissService::channel(int layer) const {
    const Impl& s = *impl_;
    if (layer < 0 || layer >= static_cast<int>(s.layers.size())) { throw std::invalid_argument("peer miss service: no such layer"); }
    MoeCpuChannel out;
    out.request      = s.request;
    out.x            = s.x;
    out.y            = s.y;
    out.done         = s.done;
    out.heartbeat    = s.heartbeat;
    out.sequence     = s.sequence;
    out.layer        = layer;
    out.max_jobs     = s.options.max_jobs;
    out.max_columns  = s.options.max_columns;
    out.pcie_divisor = 0;
    return out;
}

std::uint64_t PeerMissService::served_requests() const noexcept { return impl_->served.load(std::memory_order_relaxed); }
std::uint64_t PeerMissService::served_experts() const noexcept { return impl_->experts.load(std::memory_order_relaxed); }
void PeerMissService::set_primary_table(const std::int32_t* table, int stride) {
    Impl& s = *impl_;
    const std::lock_guard<std::mutex> lock(s.library_mutex); // between the service threads' calls
    if (s.library.primary(s.peer, table, stride) != 0) {
        const char* why = s.library.error(s.peer);
        throw std::runtime_error(std::string("peer miss service: the peer library refused the primary's table: ") +
                                 (why != nullptr ? why : "unknown error"));
    }
}

PeerMissService::NarrowStats PeerMissService::narrow_stats() const noexcept {
    const Impl& s = *impl_;
    NarrowStats out{.requests  = s.served.load(std::memory_order_relaxed),
                    .experts   = s.narrow_distinct.load(std::memory_order_relaxed),
                    .loaded    = s.narrow_loaded.load(std::memory_order_relaxed),
                    .evicted   = s.narrow_evicted.load(std::memory_order_relaxed),
                    .busy_ns   = s.narrow_busy_ns.load(std::memory_order_relaxed),
                    .host_ns   = s.narrow_host_ns.load(std::memory_order_relaxed),
                    .device_ns = s.narrow_device_ns.load(std::memory_order_relaxed)};
    for (std::size_t b = 0; b < kExpertBuckets; ++b) { out.experts_per_call[b] = s.experts_per_call[b].load(std::memory_order_relaxed); }
    for (std::size_t b = 0; b < kColumnBuckets; ++b) {
        out.columns_per_expert[b] = s.columns_per_expert[b].load(std::memory_order_relaxed);
    }
    out.entries = s.shape_entries.load(std::memory_order_relaxed);
    out.columns = s.shape_columns.load(std::memory_order_relaxed);
    out.profile_calls = s.profile_calls.load(std::memory_order_relaxed);
    for (std::size_t k = 0; k < out.profile_ns.size(); ++k) { out.profile_ns[k] = s.profile_ns[k].load(std::memory_order_relaxed); }
    if (s.timed.load(std::memory_order_relaxed)) {
        // The device's sums in mapped memory: plain reads of words the device writes between calls.
        const auto* legs = reinterpret_cast<const volatile std::uint64_t*>(s.done + kLegCountersWord);
        out.leg_ns       = legs[0];
        out.legs         = legs[1];
        out.ready_legs   = legs[2];
    }
    // The channel's own counters, on the primary (zero while they never counted; a failed copy leaves them zero).
    std::array<std::uint64_t, kLocalCounterCount> local{};
    if (cudaMemcpy(local.data(), s.sequence, sizeof(local), cudaMemcpyDefault) == cudaSuccess) {
        out.local_calls   = local[kLocalCalls];
        out.local_entries = local[kLocalEntries];
        for (std::size_t b = 0; b < kLocalExpertBuckets; ++b) { out.local_experts_per_call[b] = local[kLocalExperts + b]; }
        for (std::size_t b = 0; b < kLocalColumnBuckets; ++b) { out.local_columns_per_expert[b] = local[kLocalColumns + b]; }
        out.plan_ns   = local[kLocalPlanNs];
        out.own_ns    = local[kLocalOwnNs];
        out.published = local[kLocalPublished];
        out.wait_ns   = local[kLocalWaitNs];
    }
    return out;
}

void PeerMissService::set_timed(bool on) {
    Impl& s = *impl_;
    const std::lock_guard<std::mutex> lock(s.library_mutex);
    if (s.library.narrow_timing(s.peer, on ? 1 : 0, nullptr, nullptr) != 0) {
        const char* why = s.library.error(s.peer);
        throw std::runtime_error(std::string("peer miss service: the peer library refused the narrow timing: ") +
                                 (why != nullptr ? why : "unknown error"));
    }
    s.timed.store(on, std::memory_order_relaxed);
    // The waits read the switch with the answered sequence; a call already waiting sees it from its next look. The
    // plans and the waits read its device copy for the channel's own counters (LocalCounter).
    std::atomic_ref<std::uint32_t>(s.done[kLegSwitchWord]).store(on ? 1U : 0U, std::memory_order_release);
    const std::uint32_t local = on ? 1U : 0U;
    cuda_require(cudaMemcpy(s.sequence + 1, &local, sizeof(local), cudaMemcpyDefault), "cudaMemcpy of the counters' switch");
}

std::uint64_t PeerMissService::process_served_experts() noexcept {
    return g_process_experts.load(std::memory_order_relaxed);
}

std::string PeerMissService::failure() const { return impl_->failure_text(); }

const std::string& PeerMissService::device_name() const noexcept { return impl_->device.name; }
std::uint64_t PeerMissService::vram_bytes() const noexcept { return impl_->options.vram_bytes; }

bool PeerMissService::wide_enabled() const noexcept { return impl_->options.wide_columns > 0; }

std::uint64_t PeerMissService::served_wide_columns() const noexcept {
    return impl_->wide_served.load(std::memory_order_relaxed);
}
std::uint64_t PeerMissService::process_wide_columns() noexcept {
    return g_process_wide_columns.load(std::memory_order_relaxed);
}
std::int32_t PeerMissService::process_widest_wide_call() noexcept {
    return g_process_widest.load(std::memory_order_relaxed);
}
std::uint64_t PeerMissService::process_resident_pairs() noexcept {
    return g_process_resident_pairs.load(std::memory_order_relaxed);
}

void PeerMissService::wide_submit(const WideCall& call, cudaStream_t stream) {
    Impl& s          = *impl_;
    const Options& o = s.options;
    if (!wide_enabled()) { throw std::logic_error("peer miss service: the wide entry is off (Options::wide_columns 0)"); }
    if (call.layer < 0 || call.layer >= static_cast<int>(s.layers.size()) || call.top_k < 1 || call.top_k > o.top_k ||
        call.exchange.data == nullptr || call.exchange.dtype != DType::BF16 || call.exchange.ne[0] != o.shape.hidden ||
        call.exchange.ne[1] < 1 || call.exchange.ne[1] > o.wide_columns || call.split.count == nullptr ||
        call.split.ids == nullptr || call.split.weights == nullptr ||
        call.candidates.size() > static_cast<std::size_t>(o.experts)) {
        throw std::invalid_argument("peer miss service: a wide call is out of range");
    }
    for (const std::int32_t e : call.candidates) {
        if (e < 0 || e >= o.experts) { throw std::invalid_argument("peer miss service: a wide call's candidate is out of range"); }
    }
    if (!call.frames.empty() && call.frames.size() != static_cast<std::size_t>(o.experts)) {
        throw std::invalid_argument("peer miss service: a wide call's frame table is not one entry per expert");
    }
    std::unique_lock<std::mutex> lock(s.wide_mutex);
    Impl::WideSlot& slot = s.wide_slots[static_cast<std::size_t>(s.wide_next)];
    // A call its caller abandoned may still be running in the slot: it ends on its own (its copies wait for nothing
    // but the primary's earlier work and the peer).
    const bool free = s.wide_cv.wait_for(lock, std::chrono::nanoseconds(kPeerCallLimitNs), [&] {
        return slot.state != WideState::Submitted && slot.state != WideState::Running;
    });
    const std::string why = s.failure_text();
    if (!free || slot.state == WideState::Failed || !why.empty()) {
        throw std::runtime_error("peer miss service: the wide entry cannot take a call (" +
                                 (why.empty() ? std::string("the previous one did not end") : why) + ")");
    }
    slot.call = call;
    slot.candidates.assign(call.candidates.begin(), call.candidates.end());
    slot.frames.assign(call.frames.begin(), call.frames.end());
    slot.call.candidates = {};
    slot.call.frames     = {};
    slot.abandoned       = false;
    cuda_require(cudaEventRecord(slot.ready, stream), "cudaEventRecord");
    slot.submitted_ns = now_ns();
    slot.state        = WideState::Submitted;
    s.wide_next = (s.wide_next + 1) % static_cast<int>(s.wide_slots.size());
    s.wide_cv.notify_all();
}

PeerMissService::WideStats PeerMissService::wide_stats() {
    Impl& s = *impl_;
    for (const int slot : {0, 1}) { s.harvest_timing(slot, true); }
    const std::lock_guard<std::mutex> lock(s.wide_mutex);
    for (Impl::WideSlot& slot : s.wide_slots) { s.harvest_back(slot); }
    return s.stats;
}

void PeerMissService::wide_mark() noexcept {
    Impl& s = *impl_;
    try {
        const std::lock_guard<std::mutex> lock(s.wide_mutex);
        s.last_sums_ns = 0;
    } catch (...) {}
}

void PeerMissService::wide_join(cudaStream_t stream) {
    Impl& s = *impl_;
    // The end of the work the caller enqueued for the layer, on the stream's own clock (WideStats::primary_idle_ns);
    // the pair in this slot was recorded two joins ago, before work the wide thread has since waited for: done.
    const int timing = s.timing_slot;
    s.harvest_timing(timing, false);
    cuda_require(cudaEventRecord(s.local_done[static_cast<std::size_t>(timing)], stream), "cudaEventRecord");
    const std::int64_t blocked = now_ns();
    std::unique_lock<std::mutex> lock(s.wide_mutex);
    Impl::WideSlot& slot = s.wide_slots.at(static_cast<std::size_t>(s.wide_head)); // the oldest call not joined
    const bool ended = s.wide_cv.wait_for(lock, std::chrono::nanoseconds(kPeerCallLimitNs), [&] {
        return slot.state == WideState::Done || slot.state == WideState::Failed;
    });
    s.stats.join_wait_ns += static_cast<std::uint64_t>(now_ns() - blocked);
    if (!ended) {
        slot.abandoned = true;
        s.record_failure("a wide call did not end within 30 s");
        throw std::runtime_error("peer miss service: the peer did not compute a wide call within 30 s");
    }
    if (slot.state == WideState::Failed) {
        throw std::runtime_error("peer miss service: the peer did not compute a wide call (" + s.failure_text() + ")");
    }
    slot.state  = WideState::Idle;
    s.wide_head = (s.wide_head + 1) % static_cast<int>(s.wide_slots.size());
    lock.unlock();
    cuda_require(cudaStreamWaitEvent(stream, slot.landed, 0), "cudaStreamWaitEvent");
    cuda_require(cudaEventRecord(s.resumed[static_cast<std::size_t>(timing)], stream), "cudaEventRecord");
    s.timing_pending[static_cast<std::size_t>(timing)] = true;
    s.timing_slot                                      = 1 - timing;
}

void PeerMissService::wide_abandon() noexcept {
    Impl& s = *impl_;
    try {
        const std::lock_guard<std::mutex> lock(s.wide_mutex);
        for (Impl::WideSlot& slot : s.wide_slots) {
            if (slot.state == WideState::Submitted || slot.state == WideState::Running) {
                slot.abandoned = true;
            } else if (slot.state == WideState::Done) {
                slot.state = WideState::Idle;
            }
        }
        s.wide_head = s.wide_next; // nothing left to join
    } catch (...) {}
}

} // namespace ninfer::ops::offloaded_moe
