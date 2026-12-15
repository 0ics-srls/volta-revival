// offloaded_moe::PeerMissService (include/ninfer/ops/offloaded_sparse_moe.h): the mapped channel of the CPU miss
// service (src/ops/offloaded_sparse_moe/cpu/miss_service.cpp), answered by the peer library on a second GPU.
//
// The service thread watches the mapped request that moe_experts publishes, hands it to ninfer_peer_compute with the
// host address of each expert's record, and answers with the request's sequence.

#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/ops/peer_experts_abi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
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

std::atomic<std::uint64_t> g_process_experts{0}; // PeerMissService::process_served_experts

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

// The peer library's four functions. The handle is closed when the last user of the functions is gone.
struct Library {
    void* handle                                                = nullptr;
    int (*open)(const NinferPeerConfig*, NinferPeer**)          = nullptr;
    int (*compute)(NinferPeer*, const NinferPeerCall*)          = nullptr;
    int (*close)(NinferPeer*)                                   = nullptr;
    const char* (*error)(const NinferPeer*)                     = nullptr;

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
                                         " (not a libninfer_peer_experts.so)");
            }
            return address;
        };
        open    = reinterpret_cast<decltype(open)>(symbol("ninfer_peer_open"));
        compute = reinterpret_cast<decltype(compute)>(symbol("ninfer_peer_compute"));
        close   = reinterpret_cast<decltype(close)>(symbol("ninfer_peer_close"));
        error   = reinterpret_cast<decltype(error)>(symbol("ninfer_peer_error"));
#endif
    }
};

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

} // namespace

struct PeerMissService::Impl {
    std::vector<Layer> layers;
    Options options;
    Device device;
    Library library;                    // closed after ~Impl has closed `peer`
    NinferPeer* peer         = nullptr;
    MissRequest* request     = nullptr; // mapped
    std::uint16_t* x         = nullptr; // mapped BF16 [H, max_columns]
    std::uint16_t* y         = nullptr; // mapped BF16 [H, max_jobs * kMaxColumns]
    std::uint32_t* done      = nullptr; // mapped
    std::uint32_t* heartbeat = nullptr; // mapped, beside done; incremented atomically (see beat())
    std::uint32_t* sequence  = nullptr; // device (the primary)
    std::atomic<bool> stop{false};
    // When the call that is inside the library started (steady clock, ns); 0 while none is.
    std::atomic<std::int64_t> call_started{0};
    std::atomic<std::uint64_t> served{0}, experts{0};
    mutable std::mutex failure_mutex;
    std::string failure;
    std::thread thread, pulse_thread;

    // Owns every resource, so a constructor that throws part-way releases what it allocated; a constructed service
    // stops and joins its threads before anything is freed.
    ~Impl() {
        stop.store(true, std::memory_order_release);
        if (thread.joinable()) { thread.join(); }
        if (pulse_thread.joinable()) { pulse_thread.join(); }
        if (peer != nullptr) { (void)library.close(peer); }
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
            failure = what.empty() ? std::string("unknown exception") : std::move(what);
        } catch (...) {}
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

    void serve() {
        try {
            beat();
            std::vector<const std::uint8_t*> records(static_cast<std::size_t>(options.max_jobs));
            auto* volatile_sequence = reinterpret_cast<volatile std::uint32_t*>(&request->sequence);
            auto* volatile_done     = reinterpret_cast<volatile std::uint32_t*>(done);
            // 0 at construction, and not read here: a call may already have published request 1 (see the CPU
            // service's serve()).
            std::uint32_t seen  = 0;
            auto last           = std::chrono::steady_clock::now();
            std::uint32_t polls = 0;
            while (!stop.load(std::memory_order_acquire)) {
                const std::uint32_t current = *volatile_sequence;
                beat();
                if (current == seen) {
                    relax();
                    // Spin while decoding; after 20 ms without a request, poll every 50 us.
                    if (++polls % 4096 == 0 && std::chrono::steady_clock::now() - last > std::chrono::milliseconds(20)) {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    continue;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                seen                 = current;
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
                    // A slot entry is an atomic its owner publishes with a release store (CpuMissService::Layer).
                    const std::uint8_t* record =
                        layer.slots != nullptr
                            ? std::atomic_ref<const std::uint8_t*>(const_cast<const std::uint8_t*&>(layer.slots[r.expert[j]]))
                                  .load(std::memory_order_acquire)
                            : layer.records + static_cast<std::uint64_t>(r.expert[j]) * layer.record_stride;
                    if (record == nullptr) { throw std::runtime_error("peer miss request names an expert with no RAM copy"); }
                    records[static_cast<std::size_t>(j)] = record;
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
                call_started.store(now_ns(), std::memory_order_release);
                const int result = library.compute(peer, &call);
                call_started.store(0, std::memory_order_release);
                if (result != 0) {
                    const char* why = library.error(peer);
                    throw std::runtime_error(std::string("the peer library refused a request: ") +
                                             (why != nullptr ? why : "unknown error"));
                }
                // Counted before the answer: a caller that has seen `done` reads counters that include this request.
                served.fetch_add(1, std::memory_order_relaxed);
                experts.fetch_add(static_cast<std::uint64_t>(count), std::memory_order_relaxed);
                g_process_experts.fetch_add(static_cast<std::uint64_t>(count), std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                *volatile_done = current;
                last  = std::chrono::steady_clock::now();
                polls = 0;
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
    std::vector<NinferPeerLayer> peer_layers;
    for (const auto& layer : s.layers) {
        if ((layer.records == nullptr && layer.slots == nullptr) ||
            layer.record_stride < record_geometry(layer.format, o.shape).bytes) {
            throw std::invalid_argument("peer miss service layer is incomplete");
        }
        peer_layers.push_back({layer.record_stride, static_cast<std::uint32_t>(layer.format), o.experts});
    }
    int primary = 0;
    cuda_require(cudaGetDevice(&primary), "cudaGetDevice");
    s.device = find_device(o.device, primary);
    if (o.vram_bytes == 0) {
        // The peer's free memory, read with the peer current on this thread for the two calls only.
        std::size_t free_bytes = 0, total_bytes = 0;
        cuda_require(cudaSetDevice(s.device.ordinal), "cudaSetDevice (the peer)");
        const cudaError_t read = cudaMemGetInfo(&free_bytes, &total_bytes);
        cuda_require(cudaSetDevice(primary), "cudaSetDevice (the primary)");
        cuda_require(read, "cudaMemGetInfo (the peer)");
        if (free_bytes <= kPeerReserveBytes) {
            throw std::runtime_error("peer miss service: " + s.device.name + " has " +
                                     std::to_string(free_bytes >> 20) + " MiB free, not above the 1,024 MiB kept free");
        }
        o.vram_bytes = free_bytes - kPeerReserveBytes;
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
    cuda_require(cudaMalloc(&s.sequence, sizeof(std::uint32_t)), "cudaMalloc");
    cuda_require(cudaMemset(s.sequence, 0, sizeof(std::uint32_t)), "cudaMemset");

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
    if (s.library.open(&config, &s.peer) != 0 || s.peer == nullptr) {
        const char* why = s.library.error(nullptr);
        s.peer          = nullptr;
        throw std::runtime_error("peer miss service: " + o.library + " did not open " + s.device.name + ": " +
                                 (why != nullptr ? why : "unknown error"));
    }
    s.thread       = std::thread([&s] { s.serve(); });
    s.pulse_thread = std::thread([&s] { s.pulse(); });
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
std::uint64_t PeerMissService::process_served_experts() noexcept {
    return g_process_experts.load(std::memory_order_relaxed);
}

std::string PeerMissService::failure() const {
    const std::lock_guard<std::mutex> lock(impl_->failure_mutex);
    return impl_->failure;
}

const std::string& PeerMissService::device_name() const noexcept { return impl_->device.name; }
std::uint64_t PeerMissService::vram_bytes() const noexcept { return impl_->options.vram_bytes; }

} // namespace ninfer::ops::offloaded_moe
