// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// libninfer_peer_experts.so (include/ninfer/ops/peer_experts_abi.h): the experts a MoE layer hands off, computed on
// a second GPU. A call is one request of the CPU miss channel. The peer holds the records in a frame cache of its
// own, filled from the host address of each record the first time its expert is asked for, and computes the jobs
// with ops::moe_experts_narrow over that cache: one x column per (job, column) entry and top_k = 1, so an entry's
// output column is its own. The kernels are the engine's, whose outputs equal the host decoder's bit for bit, so y
// holds what offloaded_moe::CpuMissService writes for the same request.

#include "ninfer/ops/peer_experts_abi.h"

#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace moe = ninfer::ops::offloaded_moe;

constexpr int kJobColumns = NINFER_PEER_JOB_COLUMNS;
static_assert(kJobColumns == moe::kMaxColumns, "a peer job is one slot of the CPU miss request");

thread_local std::string g_open_error; // ninfer_peer_error(nullptr)

void cuda_require(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("peer experts ") + what + ": " + cudaGetErrorString(error));
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("peer experts: ") + message); }
}

constexpr std::uint64_t align16(std::uint64_t v) { return (v + 15) / 16 * 16; }

// Makes the peer's device current on the calling thread for one interface call, then the caller's again.
class DeviceScope {
public:
    explicit DeviceScope(int device) {
        cuda_require(cudaGetDevice(&previous_), "cudaGetDevice");
        cuda_require(cudaSetDevice(device), "cudaSetDevice");
    }
    ~DeviceScope() { (void)cudaSetDevice(previous_); }
    DeviceScope(const DeviceScope&)            = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;

private:
    int previous_ = 0;
};

// One device allocation, freed with the peer's device current (the interface functions see to that).
struct DeviceBlock {
    void* p = nullptr;
    DeviceBlock() = default;
    DeviceBlock(std::size_t bytes, const char* what) { cuda_require(cudaMalloc(&p, bytes), what); }
    ~DeviceBlock() {
        if (p != nullptr) { (void)cudaFree(p); }
    }
    DeviceBlock(const DeviceBlock&)            = delete;
    DeviceBlock& operator=(const DeviceBlock&) = delete;
    DeviceBlock(DeviceBlock&& other) noexcept : p(other.p) { other.p = nullptr; }
    DeviceBlock& operator=(DeviceBlock&& other) noexcept {
        std::swap(p, other.p);
        return *this;
    }
};

struct PinnedBlock {
    void* p = nullptr;
    PinnedBlock() = default;
    PinnedBlock(std::size_t bytes, const char* what) { cuda_require(cudaHostAlloc(&p, bytes, cudaHostAllocDefault), what); }
    ~PinnedBlock() {
        if (p != nullptr) { (void)cudaFreeHost(p); }
    }
    PinnedBlock(const PinnedBlock&)            = delete;
    PinnedBlock& operator=(const PinnedBlock&) = delete;
    PinnedBlock(PinnedBlock&& other) noexcept : p(other.p) { other.p = nullptr; }
    PinnedBlock& operator=(PinnedBlock&& other) noexcept {
        std::swap(p, other.p);
        return *this;
    }
};

struct Stream {
    cudaStream_t s = nullptr;
    Stream() { cuda_require(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~Stream() {
        if (s != nullptr) { (void)cudaStreamDestroy(s); }
    }
    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;
};

// Column target(n) of dst = column source(n) of src for the block's n, `words` 16-byte words each; a null index
// plane stands for n itself. Either plane may be mapped host memory.
__global__ void copy_columns_kernel(const uint4* __restrict__ src, const std::int32_t* __restrict__ source,
                                    uint4* __restrict__ dst, const std::int32_t* __restrict__ target, int words) {
    const int n       = static_cast<int>(blockIdx.x);
    const uint4* from = src + static_cast<std::size_t>(source != nullptr ? source[n] : n) * words;
    uint4* to         = dst + static_cast<std::size_t>(target != nullptr ? target[n] : n) * words;
    for (int i = static_cast<int>(threadIdx.x); i < words; i += static_cast<int>(blockDim.x)) { to[i] = from[i]; }
}

constexpr int kCopyThreads = 256;

struct LayerState {
    moe::RecordGeometry geometry;
    std::uint64_t record_stride = 0;  // the device's: the record bytes rounded up to 16
    std::vector<std::int32_t> frames; // [experts]: the expert's frame in the cache, or -1
};

struct FrameOwner {
    std::int32_t layer  = -1;
    std::int32_t expert = -1;
};

class Peer {
public:
    explicit Peer(const NinferPeerConfig& c);
    void compute(const NinferPeerCall& call);

private:
    // Per call, the host builds one control block and uploads it once: the layer's frame table, the two column
    // index planes, then one dispatch per narrow call.
    struct Control {
        std::size_t frames = 0, source_column = 0, target_column = 0, dispatches = 0, bytes = 0;
    };

    std::int32_t frame_of(std::int32_t layer, std::int32_t expert, const std::uint8_t* record);
    std::int32_t* control_words(std::size_t offset) const { return static_cast<std::int32_t*>(control_host_.p) + offset / 4; }
    const std::int32_t* device_words(std::size_t offset) const {
        return static_cast<const std::int32_t*>(control_device_.p) + offset / 4;
    }

    moe::MoeShape shape_{};
    std::int32_t max_jobs_ = 0, max_columns_ = 0, max_experts_ = 0;
    std::int32_t call_entries_ = 0; // entries of one narrow call
    std::vector<LayerState> layers_;
    std::uint64_t frame_stride_ = 0;
    std::vector<FrameOwner> owner_;                     // [frames]
    std::list<std::int32_t> lru_;                       // frames, the least recently used first
    std::vector<std::list<std::int32_t>::iterator> at_; // [frames]: the frame's place in lru_
    std::size_t dispatch_bytes_ = 0;
    Control control_;
    // Declared before the buffers, so it is destroyed after them.
    Stream stream_;
    DeviceBlock cache_, x_, outputs_, workspace_, control_device_;
    PinnedBlock control_host_;
    std::vector<std::int32_t> cursor_; // [max_experts] scratch of the dispatch
};

Peer::Peer(const NinferPeerConfig& c) {
    require(c.abi_version == NINFER_PEER_ABI_VERSION, "the caller was built for another version of the interface");
    require(c.layers > 0 && c.layer != nullptr, "no layer is configured");
    require(c.max_jobs >= 1 && c.max_jobs <= moe::kMaxCpuJobs && c.max_columns >= 1 &&
                c.max_columns <= moe::kMaxCpuCallColumns,
            "max_jobs or max_columns is out of range");
    shape_       = moe::MoeShape{c.hidden, c.intermediate};
    max_jobs_    = c.max_jobs;
    max_columns_ = c.max_columns;
    std::uint64_t experts_total = 0;
    for (int l = 0; l < c.layers; ++l) {
        const NinferPeerLayer& in = c.layer[l];
        require(in.experts > 0, "a layer has no experts");
        LayerState layer;
        layer.geometry      = moe::record_geometry(static_cast<QType>(in.format), shape_);
        layer.record_stride = align16(layer.geometry.bytes);
        require(in.record_stride >= layer.geometry.bytes, "a layer's record stride is below its format's record bytes");
        layer.frames.assign(static_cast<std::size_t>(in.experts), -1);
        frame_stride_  = std::max(frame_stride_, layer.record_stride);
        max_experts_   = std::max(max_experts_, in.experts);
        experts_total += static_cast<std::uint64_t>(in.experts);
        layers_.push_back(std::move(layer));
    }
    const std::uint64_t frames = std::min(c.vram_bytes / frame_stride_, experts_total);
    require(frames >= static_cast<std::uint64_t>(std::min<std::int64_t>(max_jobs_, max_experts_)),
            "the VRAM budget does not hold the experts of one call");
    require(frames <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()), "too many frames");

    // On an sm_70 build a narrow call of hmma::kMinColumns columns or more takes the FP16 tensor-core kernels, whose
    // last bits differ from the canonical route's; the peer answers with the canonical bits, so its calls stay below.
    const std::int32_t max_entries = max_jobs_ * kJobColumns;
    call_entries_ = moe::hmma::enabled() ? std::min(max_entries, moe::hmma::kMinColumns - 1) : max_entries;
    require(call_entries_ >= kJobColumns, "a narrow call must hold one job");
    // A call's jobs are split in order, a job never across two narrow calls: each but the last then has more than
    // call_entries_ - kJobColumns entries.
    const std::int32_t max_calls = max_entries / (call_entries_ - kJobColumns + 1) + 1;
    const std::int32_t call_jobs = std::min({call_entries_, max_jobs_, max_experts_});

    owner_.assign(static_cast<std::size_t>(frames), FrameOwner{});
    at_.reserve(static_cast<std::size_t>(frames));
    for (std::int32_t f = 0; f < static_cast<std::int32_t>(frames); ++f) { at_.push_back(lru_.insert(lru_.end(), f)); }
    cursor_.assign(static_cast<std::size_t>(max_experts_), 0);

    dispatch_bytes_        = ops::moe_dispatch_bytes(max_experts_, call_entries_);
    control_.frames        = 0;
    control_.source_column = static_cast<std::size_t>(max_experts_) * 4;
    control_.target_column = control_.source_column + static_cast<std::size_t>(max_entries) * 4;
    control_.dispatches    = (control_.target_column + static_cast<std::size_t>(max_entries) * 4 + 255) / 256 * 256;
    control_.bytes         = control_.dispatches + static_cast<std::size_t>(max_calls) * dispatch_bytes_;

    const std::size_t plane = static_cast<std::size_t>(max_entries) * static_cast<std::size_t>(shape_.hidden) * 2;
    cache_          = DeviceBlock(static_cast<std::size_t>(frames * frame_stride_), "cudaMalloc of the expert cache");
    x_              = DeviceBlock(plane, "cudaMalloc of x");
    outputs_        = DeviceBlock(plane, "cudaMalloc of the outputs");
    workspace_      = DeviceBlock(ops::moe_experts_narrow_workspace_bytes(shape_, call_jobs, call_entries_, call_entries_, true),
                                  "cudaMalloc of the workspace");
    control_device_ = DeviceBlock(control_.bytes, "cudaMalloc of the control block");
    control_host_   = PinnedBlock(control_.bytes, "cudaHostAlloc of the control block");
}

// The frame that holds the expert's record, most recently used from now on; a record not in the cache is copied
// from `record` into the least recently used frame, whose expert leaves the cache.
std::int32_t Peer::frame_of(std::int32_t layer, std::int32_t expert, const std::uint8_t* record) {
    LayerState& l       = layers_[static_cast<std::size_t>(layer)];
    std::int32_t& frame = l.frames[static_cast<std::size_t>(expert)];
    if (frame < 0) {
        frame             = lru_.front();
        FrameOwner& owner = owner_[static_cast<std::size_t>(frame)];
        if (owner.layer >= 0) { layers_[static_cast<std::size_t>(owner.layer)].frames[static_cast<std::size_t>(owner.expert)] = -1; }
        owner = FrameOwner{layer, expert};
        cuda_require(cudaMemcpyAsync(static_cast<std::uint8_t*>(cache_.p) + static_cast<std::uint64_t>(frame) * frame_stride_,
                                     record, l.geometry.bytes, cudaMemcpyHostToDevice, stream_.s),
                     "upload of a record");
    }
    lru_.splice(lru_.end(), lru_, at_[static_cast<std::size_t>(frame)]);
    return frame;
}

void Peer::compute(const NinferPeerCall& call) {
    require(call.layer >= 0 && call.layer < static_cast<std::int32_t>(layers_.size()), "no such layer");
    require(call.jobs >= 0 && call.jobs <= max_jobs_, "the call has too many jobs");
    if (call.jobs == 0) { return; }
    require(call.expert != nullptr && call.ncols != nullptr && call.column != nullptr && call.record != nullptr &&
                call.x != nullptr && call.y != nullptr,
            "the call is incomplete");
    require(reinterpret_cast<std::uintptr_t>(call.x) % 16 == 0 && reinterpret_cast<std::uintptr_t>(call.y) % 16 == 0,
            "x and y must be 16-byte aligned");
    LayerState& layer          = layers_[static_cast<std::size_t>(call.layer)];
    const std::int32_t experts = static_cast<std::int32_t>(layer.frames.size());

    // The entries, in job order: entry n reads x column source[n] and its output is y column target[n].
    std::int32_t* source = control_words(control_.source_column);
    std::int32_t* target = control_words(control_.target_column);
    std::int32_t entries = 0;
    for (std::int32_t j = 0; j < call.jobs; ++j) {
        require(call.expert[j] >= 0 && call.expert[j] < experts, "a job names an expert the layer does not have");
        require(call.ncols[j] >= 1 && call.ncols[j] <= kJobColumns, "a job's column count is out of range");
        require(call.record[j] != nullptr, "a job has no record");
        for (std::int32_t c = 0; c < call.ncols[j]; ++c) {
            require(call.column[j][c] >= 0 && call.column[j][c] < max_columns_, "a job reads a column x does not have");
            source[entries] = call.column[j][c];
            target[entries] = j * kJobColumns + c;
            ++entries;
        }
    }

    // Residency. The experts the call already finds in the cache are touched first, so that no frame given to one
    // of its misses is theirs (the cache holds at least the experts of one call).
    for (std::int32_t j = 0; j < call.jobs; ++j) {
        if (layer.frames[static_cast<std::size_t>(call.expert[j])] >= 0) { (void)frame_of(call.layer, call.expert[j], call.record[j]); }
    }
    for (std::int32_t j = 0; j < call.jobs; ++j) { (void)frame_of(call.layer, call.expert[j], call.record[j]); }
    std::memcpy(control_words(control_.frames), layer.frames.data(), layer.frames.size() * 4);

    // One dispatch per narrow call (ops::MoeDispatch's arrays, as offloaded_moe::plan_dispatch orders them): the
    // jobs in ascending expert id, an expert's entries in ascending order.
    struct NarrowCall {
        std::int32_t first = 0, entries = 0, jobs = 0;
    };
    std::vector<NarrowCall> calls;
    for (std::int32_t j = 0, first = 0; j < call.jobs;) {
        NarrowCall narrow{first, 0, 0};
        const std::int32_t begin = j;
        while (j < call.jobs && narrow.entries + call.ncols[j] <= call_entries_) { narrow.entries += call.ncols[j++]; }
        const ops::MoeDispatch d = ops::carve_moe_dispatch(control_words(control_.dispatches + calls.size() * dispatch_bytes_),
                                                           max_experts_, call_entries_);
        std::fill_n(d.counts, max_experts_, 0);
        for (std::int32_t k = begin; k < j; ++k) { d.counts[call.expert[k]] += call.ncols[k]; }
        d.offsets[0] = 0;
        for (std::int32_t e = 0; e < max_experts_; ++e) {
            d.offsets[e + 1] = d.offsets[e] + d.counts[e];
            cursor_[static_cast<std::size_t>(e)] = d.offsets[e];
            if (d.counts[e] > 0) { d.jobs[narrow.jobs++] = e; }
        }
        *d.job_count = narrow.jobs;
        for (std::int32_t k = begin, n = 0; k < j; ++k) {
            for (std::int32_t c = 0; c < call.ncols[k]; ++c) { d.entries[cursor_[static_cast<std::size_t>(call.expert[k])]++] = n++; }
        }
        first += narrow.entries;
        calls.push_back(narrow);
    }
    cuda_require(cudaMemcpyAsync(control_device_.p, control_host_.p, control_.dispatches + calls.size() * dispatch_bytes_,
                                 cudaMemcpyHostToDevice, stream_.s),
                 "upload of the control block");

    // x and y are mapped for every device: the peer's kernels read and write them in place.
    void* x_mapped = nullptr;
    void* y_mapped = nullptr;
    cuda_require(cudaHostGetDevicePointer(&x_mapped, const_cast<std::uint16_t*>(call.x), 0), "cudaHostGetDevicePointer of x");
    cuda_require(cudaHostGetDevicePointer(&y_mapped, call.y, 0), "cudaHostGetDevicePointer of y");

    const std::int32_t words = shape_.hidden / 8;
    copy_columns_kernel<<<entries, kCopyThreads, 0, stream_.s>>>(static_cast<const uint4*>(x_mapped),
                                                                 device_words(control_.source_column),
                                                                 static_cast<uint4*>(x_.p), nullptr, words);
    cuda_require(cudaGetLastError(), "gather of x");

    ops::MoeExpertSource records;
    records.format        = layer.geometry.format;
    records.precast_input = true;
    records.frame_base    = static_cast<const std::uint8_t*>(cache_.p);
    records.frames        = device_words(control_.frames);
    // Every expert of the call has a frame, so the host bank is never read; the Op only asks for an aligned address.
    records.host_records  = static_cast<const std::uint8_t*>(cache_.p);
    records.record_stride = layer.record_stride;
    records.frame_stride  = frame_stride_;
    const std::size_t column = static_cast<std::size_t>(shape_.hidden) * 2;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const NarrowCall& narrow = calls[i];
        const std::size_t at     = static_cast<std::size_t>(narrow.first) * column;
        const Tensor x(static_cast<std::uint8_t*>(x_.p) + at, DType::BF16, {shape_.hidden, narrow.entries});
        Tensor out(static_cast<std::uint8_t*>(outputs_.p) + at, DType::BF16, {shape_.hidden, narrow.entries});
        const ops::MoeDispatch dispatch =
            ops::carve_moe_dispatch(const_cast<std::int32_t*>(device_words(control_.dispatches + i * dispatch_bytes_)),
                                    max_experts_, call_entries_);
        ops::moe_experts_narrow(shape_, x, dispatch, records, 1, narrow.jobs, workspace_.p, out, stream_.s);
    }

    copy_columns_kernel<<<entries, kCopyThreads, 0, stream_.s>>>(static_cast<const uint4*>(outputs_.p), nullptr,
                                                                 static_cast<uint4*>(y_mapped),
                                                                 device_words(control_.target_column), words);
    cuda_require(cudaGetLastError(), "scatter of y");
    cuda_require(cudaStreamSynchronize(stream_.s), "cudaStreamSynchronize");
}

// Runs one interface call on the peer's device and turns what it throws into the interface's result and text.
template <class F>
int guarded(std::string& error, F&& body) noexcept {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        try {
            error = *e.what() != '\0' ? e.what() : "unknown exception";
        } catch (...) {}
    } catch (...) {
        try {
            error = "unknown exception";
        } catch (...) {}
    }
    return 1;
}

} // namespace

struct NinferPeer {
    int device = 0;
    std::unique_ptr<Peer> peer;
    // A failed call may leave work queued on the stream and a frame without its record: the peer then refuses
    // every later call.
    bool failed = false;
    std::string error;
};

extern "C" {

int ninfer_peer_open(const NinferPeerConfig* config, NinferPeer** out) {
    return guarded(g_open_error, [&] {
        require(config != nullptr && out != nullptr, "ninfer_peer_open needs a configuration and a result");
        auto handle    = std::make_unique<NinferPeer>();
        handle->device = config->device;
        {
            const DeviceScope scope(config->device);
            handle->peer = std::make_unique<Peer>(*config);
        }
        *out = handle.release();
    });
}

int ninfer_peer_compute(NinferPeer* peer, const NinferPeerCall* call) {
    if (peer == nullptr || peer->failed) { return 1; } // a failed peer keeps the text of its first failure
    const int result = guarded(peer->error, [&] {
        require(call != nullptr, "ninfer_peer_compute needs a call");
        const DeviceScope scope(peer->device);
        peer->peer->compute(*call);
    });
    if (result != 0) { peer->failed = true; }
    return result;
}

int ninfer_peer_close(NinferPeer* peer) {
    if (peer == nullptr) { return 0; }
    const std::unique_ptr<NinferPeer> owned(peer);
    return guarded(g_open_error, [&] {
        const DeviceScope scope(owned->device);
        // Nothing may still read the buffers when they are freed.
        (void)cudaDeviceSynchronize();
        owned->peer.reset();
    });
}

const char* ninfer_peer_error(const NinferPeer* peer) { return peer != nullptr ? peer->error.c_str() : g_open_error.c_str(); }

} // extern "C"
