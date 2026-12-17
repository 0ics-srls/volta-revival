// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// libninfer_peer_experts.so (include/ninfer/ops/peer_experts_abi.h): the experts a MoE layer hands off, computed on
// a second GPU. A call is one request of the CPU miss channel. The peer holds the records in a frame cache of its
// own, filled from the host address of each record the first time its expert is asked for, and computes the jobs
// with ops::moe_experts_narrow over that cache: one x column per (job, column) entry and top_k = 1, so an entry's
// output column is its own. The kernels are the engine's, whose outputs equal the host decoder's bit for bit, so y
// holds what offloaded_moe::CpuMissService writes for the same request.
//
// The wide entry (ninfer_peer_compute_wide) takes a prefill layer call's columns that route to experts the primary
// does not hold: per piece (peer_wide::piece_end), ops::moe_dispatch over the routed ids (-1 for a slot the primary
// computes: not dispatched), ops::moe_experts_narrow at the piece's width over the same frame cache (on sm_70 the
// FP16 tensor-core kernels from 64 columns up; Q8_0 records on the role-split kernels, enable_q8_role_split), and
// wide_sums_kernel: each column's peer slots' weighted outputs in slot order (moe_combine's chain). Three streams
// overlap the next piece's upload, this piece's experts and the previous piece's download; with the whole routing
// first (version 5) a fourth copies every piece's missing records ahead of its experts.
//
// The armed entry (version 9, ninfer_peer_arm) queues a narrow call before its request exists: armed_take_kernel waits
// on the device for the caller's next request and builds the call's control there from a device copy of the frame
// tables, fused_input_kernel casts its columns, ops::moe_experts_narrow computes it over grids sized for kArmedJobs
// experts (the ones past the call's end return at once), and armed_answer_kernel writes y and then the request's
// sequence to the caller's done word. A request it cannot answer there goes back to the host (ninfer_peer_compute).

#include "ninfer/ops/peer_experts_abi.h"

#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"
#include "ops/offloaded_sparse_moe/cuda/precast_group.cuh"
#include "ops/offloaded_sparse_moe/peer/peer_wide.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

struct Event {
    cudaEvent_t e = nullptr;
    Event() { cuda_require(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate"); }
    ~Event() {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    Event(const Event&)            = delete;
    Event& operator=(const Event&) = delete;
};

// A timing event (NinferPeerWideTimes).
struct TimedEvent {
    cudaEvent_t e = nullptr;
    TimedEvent() { cuda_require(cudaEventCreate(&e), "cudaEventCreate"); }
    ~TimedEvent() {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    TimedEvent(const TimedEvent&)            = delete;
    TimedEvent& operator=(const TimedEvent&) = delete;
};

// One piece's stage boundaries: upload (in), load, dispatch, experts and combine (the compute stream), download (out).
struct StageEvents {
    TimedEvent up0, up1, ld0, ld1, c0, c1, c2, c3, d0, d1;
};

double elapsed_ms(const TimedEvent& from, const TimedEvent& to) {
    float ms = 0.0F;
    cuda_require(cudaEventElapsedTime(&ms, from.e, to.e), "cudaEventElapsedTime");
    return static_cast<double>(ms);
}

// The wide entry's streams beside the compute stream (Peer::stream_), and the events of its two buffer sets. With the
// whole routing first (NinferPeerWideCall::routed) the records go up on `load`, each piece's marked by its event in
// `loads` (as many as the call has pieces).
struct WideStreams {
    Stream in, out, load;
    std::array<Event, 2> landed, computed, copied;
    std::array<Event, 2> fetched; // the upload from each fetch staging buffer
    std::array<StageEvents, 2> stage; // with NinferPeerWideCall::times
    TimedEvent begin;                  // the first upload's start
    std::vector<std::unique_ptr<Event>> loads;
};

// A piece's stage times, once its download is done.
void add_stage_times(NinferPeerWideTimes& t, const StageEvents& e) {
    t.upload_ms += elapsed_ms(e.up0, e.up1);
    t.load_ms += elapsed_ms(e.ld0, e.ld1);
    t.dispatch_ms += elapsed_ms(e.c0, e.c1);
    t.experts_ms += elapsed_ms(e.c1, e.c2);
    t.combine_ms += elapsed_ms(e.c2, e.c3);
    t.download_ms += elapsed_ms(e.d0, e.d1);
}

// Widest piece of the wide entry (its buffers grow with it).
constexpr std::int32_t kMaxWideColumns = 1 << 16;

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

// NINFER_PEER_FUSED_INPUT: a narrow call's input in one launch. CTA c < columns casts x column c (mapped host memory,
// read once; four lanes a group, precast_group: the narrow route's own precast, so the same codes) and writes its A8
// codes and scales to every entry n whose column source[n] is c, in the planes the narrow kernels take
// (ops::MoeA8Input: codes [entries][hidden], scales [entries][groups]). The CTAs after them copy the control words the
// kernels read, the ranges [from[r], from[r] + words[r]) of the host block to the same places of the device block.
// kCopyThreads lanes cast one column (hidden / 32 groups of four lanes each); source: `entries` words of mapped memory.
// `counted` (the armed answer, ArmedPlan::entries and columns): the call's entries and columns are read there instead,
// and the grid's CTAs past them do nothing.
struct ControlRanges {
    int from[2], words[2];
};
__global__ void __launch_bounds__(kCopyThreads)
    fused_input_kernel(const uint4* __restrict__ x, const std::int32_t* __restrict__ source, int entries, int columns,
                       int hidden, std::int8_t* __restrict__ codes, float* __restrict__ scales,
                       const std::int32_t* __restrict__ control_host, std::int32_t* __restrict__ control_device,
                       ControlRanges ranges, int control_ctas, const std::int32_t* __restrict__ counted) {
    if (counted != nullptr) {
        entries = counted[0];
        columns = counted[1];
    }
    if (static_cast<int>(blockIdx.x) >= columns) {
        const int k = static_cast<int>(blockIdx.x) - columns;
        for (int r = 0; r < 2; ++r) {
            for (int w = k * kCopyThreads + static_cast<int>(threadIdx.x); w < ranges.words[r]; w += control_ctas * kCopyThreads) {
                control_device[ranges.from[r] + w] = control_host[ranges.from[r] + w];
            }
        }
        return;
    }
    extern __shared__ std::int32_t column_of[]; // [entries]: the call's source columns, read once
    for (int n = static_cast<int>(threadIdx.x); n < entries; n += kCopyThreads) { column_of[n] = source[n]; }
    __syncthreads();
    constexpr int kLanes = ops::offloaded_moe::device::kPrecastLanes;
    const int c = static_cast<int>(blockIdx.x), groups = hidden / 32;
    const int group = static_cast<int>(threadIdx.x) / kLanes, part = static_cast<int>(threadIdx.x) % kLanes;
    const uint4 raw = x[static_cast<std::size_t>(c) * (hidden / 8) + static_cast<std::size_t>(group) * kLanes + part];
    int words[2];
    const float scale = ops::offloaded_moe::device::precast_group(raw, words);
    for (int n = 0; n < entries; ++n) {
        if (column_of[n] != c) { continue; }
        *reinterpret_cast<int2*>(codes + (static_cast<std::size_t>(n) * groups + group) * 32 + 8 * part) =
            make_int2(words[0], words[1]);
        if (part == 0) { scales[static_cast<std::size_t>(n) * groups + group] = scale; }
    }
}

// The CTAs fused_input_kernel copies the control words with.
constexpr int kControlCtas = 2;

// ---------------------------------------------------------------------------------------- the armed answer

// The caller's channel as the peer's kernels address it (ninfer_peer_channel: mapped host memory).
struct ArmedChannel {
    const std::uint32_t* sequence = nullptr;
    const std::int32_t* layer     = nullptr;
    const std::int32_t* jobs      = nullptr;
    const std::int32_t* expert    = nullptr;
    const std::int32_t* ncols     = nullptr;
    const std::int32_t* column    = nullptr; // [jobs][kJobColumns]
    const uint4* x                = nullptr;
    uint4* y                      = nullptr;
    std::uint32_t* done           = nullptr;
};

// What armed_take_kernel decided, for the kernels after it (device memory): the call's entries and x columns (read as
// fused_input_kernel's `counted`), the request's sequence and the outcome (NINFER_PEER_ARMED_*); armed_answer_kernel's
// CTAs count their arrivals in `arrivals`.
struct ArmedPlan {
    std::int32_t entries;
    std::int32_t columns;
    std::uint32_t sequence;
    std::int32_t outcome;
    std::uint32_t arrivals;
};

// An armed answer's bounds: the layers and the experts of each, the channel's jobs and x columns, and one narrow call's
// entries and experts (the grids of the kernels after armed_take_kernel).
struct ArmedLimits {
    int layers, experts, max_jobs, max_columns, entries, jobs;
};

constexpr int kArmedThreads = 256;
// Entries of an armed answer, at most: below the width of sm_70's tensor-core kernels and of sm_89's wide Q8_0 route
// (64 columns), so its call takes the narrow kernels on either card.
constexpr int kArmedEntries = 63;
constexpr int kArmedJobs    = 16; // experts of an armed answer, at most: the expert kernels' grids are sized for them
// The armed answer's host block (pinned, read by the device through its mapping): the state word armed_answer_kernel
// writes last (outcome << 32 | sequence; 0 while the queued work runs), the cancel word the host writes, and the
// request as armed_take_kernel read it: layer, jobs, then each job's expert, its columns' count and its columns.
constexpr std::size_t kArmedState = 0, kArmedCancel = 8, kArmedServed = 16;
constexpr std::size_t kServedExpert = 2, kServedNcols = kServedExpert + kArmedEntries,
                      kServedColumn = kServedNcols + kArmedEntries;
constexpr std::size_t kArmedHostBytes = kArmedServed + (kServedColumn + static_cast<std::size_t>(kArmedEntries) * kJobColumns) * 4;

__device__ __forceinline__ std::uint32_t load_volatile(const std::uint32_t* p) {
    return *reinterpret_cast<const volatile std::uint32_t*>(p);
}
__device__ __forceinline__ std::int32_t load_volatile(const std::int32_t* p) {
    return *reinterpret_cast<const volatile std::int32_t*>(p);
}

// Thread 0 of armed_take_kernel looks at the host's cancel word once in this many looks at the request's sequence (each
// look is a round trip over PCIe).
constexpr int kCancelLooks = 16;

// The armed answer's first kernel, one CTA. Thread 0 waits for a request whose sequence differs from `seen` (or for
// the host's cancel word); the CTA then reads the request in one round trip (the fields of its first kArmedEntries job
// slots, whatever its job count), checks it, and writes what the narrow kernels read of the control ninfer_peer_compute
// builds for one narrow call: the frames of the call's experts, the source and target column planes, and of the
// dispatch the jobs (the experts in ascending id), job_count, the entries (an expert's in job order) and the offsets of
// the call's experts (offsets[e] and offsets[e + 1]; the others are not read). A request it cannot answer (one the host
// would refuse, an expert the cache does not hold, more entries or experts than the grids after it take) is left to the
// host: job_count and the plan's entries 0, so the kernels after it do nothing.
__global__ void __launch_bounds__(kArmedThreads)
    armed_take_kernel(ArmedChannel ch, std::uint32_t seen, const std::uint32_t* cancel,
                      const std::int32_t* __restrict__ table, ArmedLimits lim, std::int32_t* __restrict__ source,
                      std::int32_t* __restrict__ target, std::int32_t* __restrict__ frames, ops::MoeDispatch d,
                      ArmedPlan* __restrict__ plan, std::int32_t* __restrict__ served) {
    __shared__ std::uint32_t s_sequence;
    __shared__ int s_layer, s_jobs, s_bad, s_cancelled, s_entries, s_columns, s_distinct;
    __shared__ int s_expert[kArmedEntries], s_ncols[kArmedEntries], s_first[kArmedEntries];
    __shared__ int s_column[kArmedEntries][kJobColumns];
    const int t = static_cast<int>(threadIdx.x);
    if (t == 0) {
        std::uint32_t sequence = seen;
        int cancelled          = 0;
        for (int look = 1;; ++look) {
            sequence = load_volatile(ch.sequence);
            if (sequence != seen) { break; }
            if (look % kCancelLooks == 0 && load_volatile(cancel) != 0) {
                cancelled = 1;
                break;
            }
        }
        __threadfence_system(); // the request's fields after its sequence, as the primary wrote them before it
        s_sequence  = sequence;
        s_cancelled = cancelled;
        s_bad       = cancelled;
        s_layer     = -1;
        s_jobs = s_entries = s_columns = s_distinct = 0;
    }
    __syncthreads();
    if (s_cancelled == 0) {
        if (t == 0) {
            s_layer = load_volatile(ch.layer);
            s_jobs  = load_volatile(ch.jobs);
        }
        // Consecutive threads read consecutive words: a warp's load is one request of 128 bytes over PCIe.
        const int slots = min(kArmedEntries, lim.max_jobs);
        if (t < slots) {
            s_expert[t] = load_volatile(ch.expert + t);
            s_ncols[t]  = load_volatile(ch.ncols + t);
        }
        for (int i = t; i < slots * kJobColumns; i += kArmedThreads) {
            s_column[i / kJobColumns][i % kJobColumns] = load_volatile(ch.column + i);
        }
    }
    __syncthreads();
    if (t == 0 && s_bad == 0) {
        s_bad = s_layer < 0 || s_layer >= lim.layers || s_jobs < 1 || s_jobs > lim.max_jobs || s_jobs > lim.entries;
    }
    __syncthreads();
    const std::size_t row = static_cast<std::size_t>(s_bad != 0 ? 0 : s_layer) * static_cast<std::size_t>(lim.experts);
    if (s_bad == 0 && t < s_jobs) {
        const int e = s_expert[t], n = s_ncols[t];
        bool bad    = e < 0 || e >= lim.experts || n < 1 || n > kJobColumns || table[row + static_cast<std::size_t>(e)] < 0;
        int columns = 0;
        for (int c = 0; c < n && !bad; ++c) {
            bad     = s_column[t][c] < 0 || s_column[t][c] >= lim.max_columns;
            columns = max(columns, s_column[t][c] + 1);
        }
        if (bad) { atomicOr(&s_bad, 1); }
        atomicMax(&s_columns, columns);
    }
    __syncthreads();
    if (t == 0 && s_bad == 0) {
        int entries = 0;
        for (int j = 0; j < s_jobs; ++j) {
            s_first[j] = entries;
            entries += s_ncols[j];
        }
        s_entries = entries;
        if (entries > lim.entries) { s_bad = 1; }
    }
    __syncthreads();
    if (s_bad == 0 && t < s_jobs) {
        // Job t's expert e: its rank among the call's experts (each counted at its first job), the entries of the
        // experts below it, its own, and its own before this job.
        const int e = s_expert[t];
        bool lead   = true;
        int rank = 0, below = 0, own = 0, before = 0;
        for (int k = 0; k < s_jobs; ++k) {
            const int other = s_expert[k];
            if (other < e) {
                below += s_ncols[k];
                bool first = true;
                for (int i = 0; i < k && first; ++i) { first = s_expert[i] != other; }
                rank += first ? 1 : 0;
            } else if (other == e) {
                own += s_ncols[k];
                before += k < t ? s_ncols[k] : 0;
                lead = lead && k >= t;
            }
        }
        if (lead) {
            d.jobs[rank]      = e;
            d.offsets[e]      = below;
            d.offsets[e + 1]  = below + own; // the next expert's start, should it be in the call
            frames[e]         = table[row + static_cast<std::size_t>(e)];
            atomicAdd(&s_distinct, 1);
        }
        for (int c = 0; c < s_ncols[t]; ++c) {
            const int n              = s_first[t] + c;
            d.entries[below + before + c] = n;
            source[n]                = s_column[t][c];
            target[n]                = t * kJobColumns + c;
        }
        served[kServedExpert + t] = e;
        served[kServedNcols + t]  = s_ncols[t];
        for (int c = 0; c < kJobColumns; ++c) { served[kServedColumn + static_cast<std::size_t>(t) * kJobColumns + c] = s_column[t][c]; }
    }
    __syncthreads();
    if (t == 0) {
        const int outcome = s_cancelled != 0                    ? NINFER_PEER_ARMED_CANCELLED
                            : s_bad != 0 || s_distinct > lim.jobs ? NINFER_PEER_ARMED_LEFT
                                                                : NINFER_PEER_ARMED_ANSWERED;
        const bool answered = outcome == NINFER_PEER_ARMED_ANSWERED;
        served[0]           = s_layer;
        served[1]           = answered ? s_jobs : 0;
        *d.job_count        = answered ? s_distinct : 0;
        plan->entries       = answered ? s_entries : 0;
        plan->columns       = answered ? s_columns : 0;
        plan->sequence      = s_cancelled != 0 ? 0U : s_sequence;
        plan->outcome       = outcome;
        __threadfence_system();
    }
}

// The armed answer's last kernel: CTA n below the call's entries copies entry n's output to its y column (the target
// plane); the last CTA to finish then writes the request's sequence to done (an answered request), and the state word.
__global__ void __launch_bounds__(kCopyThreads)
    armed_answer_kernel(const uint4* __restrict__ outputs, const std::int32_t* __restrict__ target, uint4* y, int words,
                        ArmedPlan* plan, std::uint32_t* done, std::uint64_t* state) {
    const int n = static_cast<int>(blockIdx.x);
    if (n < plan->entries) {
        const uint4* from = outputs + static_cast<std::size_t>(n) * words;
        uint4* to         = y + static_cast<std::size_t>(target[n]) * words;
        for (int i = static_cast<int>(threadIdx.x); i < words; i += static_cast<int>(blockDim.x)) { to[i] = from[i]; }
    }
    // One system fence a CTA, after the barrier: it orders the whole CTA's y writes (fences are cumulative) before the
    // CTA's arrival. A fence by every thread costs the call about 15 us on the V100.
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    __threadfence_system();
    if (atomicAdd(&plan->arrivals, 1U) == gridDim.x - 1) {
        __threadfence();
        plan->arrivals = 0;
        const auto outcome  = static_cast<std::uint32_t>(*reinterpret_cast<volatile std::int32_t*>(&plan->outcome));
        const auto sequence = *reinterpret_cast<volatile std::uint32_t*>(&plan->sequence);
        if (outcome == NINFER_PEER_ARMED_ANSWERED) {
            *reinterpret_cast<volatile std::uint32_t*>(done) = sequence;
            __threadfence_system();
        }
        *reinterpret_cast<volatile std::uint64_t*>(state) = static_cast<std::uint64_t>(outcome) << 32U | sequence;
    }
}

// A wide piece's sums: y[:, t] = bf16(the FP32 fma chain, in slot order, of weights[i, t] * outputs[:, t K + i] over the
// slots with ids[i, t] >= 0), then + 0 (ops::moe_combine's chain with a zero shared term and zero outputs for the other
// slots, bit for bit: those add +0, which only turns a -0 sum into +0). The other slots' outputs are not read: the
// tensor-core routes use `outputs` as scratch (x cast to FP16), so they are not zero.
__global__ void wide_sums_kernel(const __nv_bfloat16* __restrict__ outputs, const std::int32_t* __restrict__ ids,
                                 const float* __restrict__ weights, int hidden, int top_k,
                                 __nv_bfloat16* __restrict__ y) {
    const int t = static_cast<int>(blockIdx.x);
    const std::size_t row = static_cast<std::size_t>(t) * top_k;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {
        float sum = 0.0F;
        for (int k = 0; k < top_k; ++k) {
            if (ids[row + k] < 0) { continue; }
            sum = __fmaf_rn(weights[row + k], __bfloat162float(outputs[(row + k) * hidden + d]), sum);
        }
        y[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(__fadd_rn(sum, 0.0F));
    }
}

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
    // `c` is a whole version 2 configuration (ninfer_peer_open completes a version 1 one).
    explicit Peer(const NinferPeerConfig& c);
    void compute(const NinferPeerCall& call);
    // `counted`: the caller's times hold the version 5 counts (loaded, evicted).
    void compute_wide(const NinferPeerWideCall& call, bool counted);
    std::uint64_t loaded() const noexcept { return loaded_; }
    std::uint64_t evicted() const noexcept { return evicted_; }
    // ninfer_peer_primary: where the primary's residency is (null: not given).
    void set_primary(const std::int32_t* table, std::int32_t stride) {
        require(table == nullptr || stride >= max_experts_, "the primary's table stride is below a layer's experts");
        primary_        = table;
        primary_stride_ = stride;
    }
    // ninfer_peer_narrow_timing.
    void narrow_timing(bool enable, std::uint64_t* host_ns, std::uint64_t* device_ns) {
        if (enable && !narrow_events_) { narrow_events_ = std::make_unique<std::array<TimedEvent, 2>>(); }
        narrow_timed_ = enable;
        if (host_ns != nullptr) { *host_ns = narrow_host_ns_; }
        if (device_ns != nullptr) { *device_ns = narrow_device_ns_; }
    }
    // The armed entry: ninfer_peer_channel, ninfer_peer_arm, ninfer_peer_armed_end and ninfer_peer_disarm.
    void set_channel(const NinferPeerChannel& c);
    const volatile std::uint64_t* arm(std::uint32_t seen);
    NinferPeerArmed armed_end() {
        finish_armed(false);
        return ended_;
    }
    NinferPeerArmed disarm() {
        finish_armed(true);
        return ended_;
    }
    // A queued armed answer that has taken no request ends without waiting for one (ninfer_peer_close, whose device
    // synchronization then waits for the queued work).
    void cancel_armed() noexcept {
        if (armed_) { *reinterpret_cast<volatile std::uint32_t*>(armed_block() + kArmedCancel) = 1; }
    }

private:
    // The queued armed answer's end (with `cancel`, cancelled first if it has taken no request): waits for its state
    // word, keeps the outcome in ended_ and touches an answered call's experts. Nothing queued: nothing.
    void finish_armed(bool cancel);
    // A narrow call's times, its stream done: the device time (`timed`) and the stage split (profile_).
    void add_narrow_times(bool timed);
    // Per call, the host builds one control block and uploads it once: the layer's frame table, the two column
    // index planes, then one dispatch per narrow call.
    struct Control {
        std::size_t frames = 0, source_column = 0, target_column = 0, dispatches = 0, bytes = 0;
    };

    // The record's upload, when it misses, goes on stream `on`.
    std::int32_t frame_of(std::int32_t layer, std::int32_t expert, const std::uint8_t* record, cudaStream_t on);
    // The experts ids[first, first + count) route to: the held ones touched, then, with `load`, each missing one
    // loaded on stream `on`.
    void load_range(const NinferPeerWideCall& call, LayerState& layer, const std::vector<std::uint8_t>& named,
                    const std::vector<const std::uint8_t*>& source, std::size_t first, std::size_t count, bool load,
                    cudaStream_t on);
    // The layer's frame table up to the wide block on stream_, through pinned buffer `s`.
    void upload_frames(const LayerState& layer, int s);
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
    // The wide entry (config wide_columns > 0): its piece width, routed experts a column and block layout.
    std::int32_t wide_columns_ = 0, wide_top_k_ = 0;
    moe::peer_wide::Layout wide_;
    // Declared before the buffers, so they are destroyed after them.
    Stream stream_;
    std::unique_ptr<WideStreams> wide_streams_;
    DeviceBlock cache_, x_, outputs_, workspace_, control_device_, wide_block_;
    // Pinned: the wide frame table's two upload buffers, and two staging buffers for fetched records.
    PinnedBlock control_host_, wide_frames_host_, wide_staging_;
    std::vector<std::int32_t> cursor_; // [max_experts] scratch of the dispatch
    std::vector<std::int32_t> routed_; // load_piece's scratch: a piece's distinct experts
    std::vector<std::uint8_t> seen_;
    std::uint64_t fetches_ = 0; // records fetched so far (their staging buffer alternates)
    std::uint64_t loaded_ = 0, evicted_ = 0; // records copied into the cache, and of them those that displaced one
    // ninfer_peer_primary's table, and per frame the call that last touched it (call_ counts the calls): frame_of's
    // victim among the first kPrimaryScan frames of lru_ whose record the primary holds, never one of the running call.
    static constexpr int kPrimaryScan = 256;
    const std::int32_t* primary_   = nullptr;
    std::int32_t primary_stride_   = 0;
    std::vector<std::uint64_t> touched_; // [frames]
    std::uint64_t call_ = 0;
    // The frame to give a record that misses: see primary_.
    std::int32_t victim() const;
    // ninfer_peer_narrow_timing: on, the two events around a narrow call's stream work, and the sums.
    bool narrow_timed_ = false;
    std::unique_ptr<std::array<TimedEvent, 2>> narrow_events_;
    std::uint64_t narrow_host_ns_ = 0, narrow_device_ns_ = 0;
    // The narrow calls' kernels (read at open, the same bits either way): NINFER_PEER_NARROW_FIT=1 sizes the column
    // template to the call's widest expert instead of all its entries; NINFER_PEER_NARROW_REGISTERS=1 takes the register
    // gate/up kernel (GateUpVariant::Registers) instead of the staged one.
    bool narrow_fit_ = false, narrow_registers_ = false;
    // NINFER_PEER_GATHER_ONCE=1 (read at open): a narrow call's x columns cross the link once, into x_once_.
    // NINFER_PEER_FUSED_INPUT=1: one launch casts each x column read once to the entries' A8 planes in a8_ (codes
    // [max_jobs * 8][hidden], then scales [max_jobs * 8][hidden / 32]) and copies the control words the kernels read
    // (fused_input_kernel); the gather, the precast and the control block's copy are left out.
    bool gather_once_ = false, fused_input_ = false;
    DeviceBlock x_once_, a8_;
    // NINFER_PEER_NARROW_PROFILE=1: the narrow calls' stream split by six events (ninfer_peer_narrow_profile's stages):
    // before (from the call's entry to its first launch: the stream idle while the host makes the call's control),
    // input (the control block and the gather, or the fused input: x read across the link), gate/up and down (the
    // expert kernels: this card's memory alone; events[3] is recorded between them by moe_experts_narrow), and scatter
    // (y written across the link); summed in nanoseconds, and printed when the peer closes.
    struct NarrowProfile {
        std::array<TimedEvent, 6> events;
        std::array<std::uint64_t, 5> ns{};
        std::uint64_t calls = 0;
    };
    cudaEvent_t gate_up_done() const { return profile_ ? profile_->events[3].e : nullptr; }
    std::unique_ptr<NarrowProfile> profile_;
    // The armed entry (ninfer_peer_channel): the channel's device addresses; the frame table of every layer on the device
    // (table_, [layers][max_experts]) and its pinned copy, whose rows frame_of keeps and marks dirty, uploaded before
    // each answer is queued; the host block (kArmedState ...) and the plan. armed_: an answer is queued; ended_: how the
    // last one ended. An answer's narrow call holds armed_entries_ entries and armed_jobs_ experts at most.
    bool channel_set_ = false, armed_ = false, armed_timed_ = false;
    ArmedChannel channel_;
    DeviceBlock table_, plan_;
    PinnedBlock table_host_, armed_host_;
    std::vector<std::uint8_t> table_dirty_; // [layers]
    std::int32_t armed_entries_ = 0, armed_jobs_ = 0;
    NinferPeerArmed ended_{NINFER_PEER_ARMED_CANCELLED, 0, -1, 0, nullptr, nullptr, nullptr};
    std::uint8_t* armed_block() const { return static_cast<std::uint8_t*>(armed_host_.p); }
    void profile_mark(int k) {
        if (profile_) { cuda_require(cudaEventRecord(profile_->events[static_cast<std::size_t>(k)].e, stream_.s), "cudaEventRecord"); }
    }
public:
    ~Peer() {
        if (!profile_ || profile_->calls == 0) { return; }
        const double n = static_cast<double>(profile_->calls);
        std::fprintf(stderr,
                     "peer narrow profile: %llu calls, a call: before %.1f us, control and gather %.1f us, gate/up %.1f us, "
                     "down %.1f us, scatter %.1f us\n",
                     static_cast<unsigned long long>(profile_->calls), static_cast<double>(profile_->ns[0]) * 1e-3 / n,
                     static_cast<double>(profile_->ns[1]) * 1e-3 / n, static_cast<double>(profile_->ns[2]) * 1e-3 / n,
                     static_cast<double>(profile_->ns[3]) * 1e-3 / n, static_cast<double>(profile_->ns[4]) * 1e-3 / n);
    }
    // ninfer_peer_narrow_profile: the calls profiled and their stages' sums (none without NINFER_PEER_NARROW_PROFILE).
    void narrow_profile(std::uint64_t* calls, std::uint64_t* ns) const {
        *calls = profile_ ? profile_->calls : 0;
        for (std::size_t k = 0; k < 5; ++k) { ns[k] = profile_ ? profile_->ns[k] : 0; }
    }
};

Peer::Peer(const NinferPeerConfig& c) {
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
    if (c.wide_columns != 0) {
        require(c.wide_columns >= 1 && c.wide_columns <= kMaxWideColumns && c.wide_top_k >= 1 &&
                    c.wide_top_k <= NINFER_PEER_MAX_TOP_K,
                "wide_columns or wide_top_k is out of range");
        // A wide call may name any expert of a layer: all of them must fit at once.
        require(frames >= static_cast<std::uint64_t>(max_experts_),
                "the VRAM budget does not hold every expert of a layer, which a wide call may name");
        wide_columns_ = c.wide_columns;
        wide_top_k_   = c.wide_top_k;
        wide_         = moe::peer_wide::layout(shape_, max_experts_, wide_top_k_, wide_columns_);
        // Q8_0 records' wide pieces on sm_70's role-split kernels rather than the Q8_0 block kernels: measured on
        // Swift Q8 (16,384-column calls) as the peer leg's bound. NINFER_PEER_Q8_RS=0 keeps the block kernels. This
        // copy of the Op is the library's own: the engine's kernels are unchanged. The narrow entry's calls stay below
        // the tensor-core width and never meet it.
        const char* q8_rs = std::getenv("NINFER_PEER_Q8_RS");
        moe::hmma::enable_q8_role_split(q8_rs == nullptr || std::strcmp(q8_rs, "0") != 0);
    }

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
    touched_.assign(static_cast<std::size_t>(frames), 0);
    const auto on = [](const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && std::strcmp(v, "1") == 0;
    };
    narrow_fit_       = on("NINFER_PEER_NARROW_FIT");
    narrow_registers_ = on("NINFER_PEER_NARROW_REGISTERS");
    gather_once_      = on("NINFER_PEER_GATHER_ONCE");
    fused_input_      = on("NINFER_PEER_FUSED_INPUT");
    require(!fused_input_ || shape_.hidden / 32 * ops::offloaded_moe::device::kPrecastLanes == kCopyThreads,
            "NINFER_PEER_FUSED_INPUT casts a column with one block: the hidden size must be 2048");
    if (on("NINFER_PEER_NARROW_PROFILE")) { profile_ = std::make_unique<NarrowProfile>(); }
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
    if (gather_once_) {
        x_once_ = DeviceBlock(static_cast<std::size_t>(max_columns_) * static_cast<std::size_t>(shape_.hidden) * 2,
                              "cudaMalloc of x's columns");
    }
    if (fused_input_) {
        a8_ = DeviceBlock(static_cast<std::size_t>(max_entries) * static_cast<std::size_t>(shape_.hidden) * 2,
                          "cudaMalloc of the A8 planes"); // codes (1 byte a value) and scales (4 bytes a 32)
    }
    outputs_        = DeviceBlock(plane, "cudaMalloc of the outputs");
    workspace_      = DeviceBlock(ops::moe_experts_narrow_workspace_bytes(shape_, call_jobs, call_entries_, call_entries_, true),
                                  "cudaMalloc of the workspace");
    control_device_ = DeviceBlock(control_.bytes, "cudaMalloc of the control block");
    control_host_   = PinnedBlock(control_.bytes, "cudaHostAlloc of the control block");
    if (wide_columns_ > 0) {
        wide_streams_     = std::make_unique<WideStreams>();
        wide_block_       = DeviceBlock(wide_.bytes, "cudaMalloc of the wide entry's buffers");
        wide_frames_host_ = PinnedBlock(2 * static_cast<std::size_t>(max_experts_) * 4, "cudaHostAlloc of the wide frame table");
        wide_staging_     = PinnedBlock(2 * static_cast<std::size_t>(frame_stride_), "cudaHostAlloc of the fetch staging");
    }
}

std::int32_t Peer::victim() const {
    if (primary_ != nullptr) {
        int scanned = 0;
        for (auto it = lru_.begin(); it != lru_.end() && scanned < kPrimaryScan; ++it, ++scanned) {
            const std::int32_t f     = *it;
            const FrameOwner& owner  = owner_[static_cast<std::size_t>(f)];
            if (owner.layer < 0 || touched_[static_cast<std::size_t>(f)] == call_) { continue; }
            // The caller's table, written by its own thread: a relaxed read of a hint.
            const std::int32_t held = __atomic_load_n(
                primary_ + static_cast<std::size_t>(owner.layer) * static_cast<std::size_t>(primary_stride_) + owner.expert,
                __ATOMIC_RELAXED);
            if (held >= 0) { return f; }
        }
    }
    return lru_.front();
}

// The frame that holds the expert's record, most recently used from now on; a record not in the cache is copied
// from `record` into the frame victim() gives, whose expert leaves the cache.
std::int32_t Peer::frame_of(std::int32_t layer, std::int32_t expert, const std::uint8_t* record, cudaStream_t on) {
    LayerState& l       = layers_[static_cast<std::size_t>(layer)];
    std::int32_t& frame = l.frames[static_cast<std::size_t>(expert)];
    if (frame < 0) {
        frame             = victim();
        FrameOwner& owner = owner_[static_cast<std::size_t>(frame)];
        // The armed entry's copy of the frame tables, uploaded before the next answer is queued.
        const auto mirror = [&](std::int32_t l_at, std::int32_t e_at, std::int32_t value) {
            if (!channel_set_) { return; }
            static_cast<std::int32_t*>(table_host_.p)[static_cast<std::size_t>(l_at) * static_cast<std::size_t>(max_experts_) +
                                                      static_cast<std::size_t>(e_at)] = value;
            table_dirty_[static_cast<std::size_t>(l_at)] = 1;
        };
        if (owner.layer >= 0) {
            layers_[static_cast<std::size_t>(owner.layer)].frames[static_cast<std::size_t>(owner.expert)] = -1;
            mirror(owner.layer, owner.expert, -1);
            ++evicted_;
        }
        mirror(layer, expert, frame);
        owner = FrameOwner{layer, expert};
        ++loaded_;
        cuda_require(cudaMemcpyAsync(static_cast<std::uint8_t*>(cache_.p) + static_cast<std::uint64_t>(frame) * frame_stride_,
                                     record, l.geometry.bytes, cudaMemcpyHostToDevice, on),
                     "upload of a record");
    }
    lru_.splice(lru_.end(), lru_, at_[static_cast<std::size_t>(frame)]);
    touched_[static_cast<std::size_t>(frame)] = call_;
    return frame;
}

void Peer::compute(const NinferPeerCall& call) {
    finish_armed(true); // the stream, and the frames, are this call's from here on
    require(call.layer >= 0 && call.layer < static_cast<std::int32_t>(layers_.size()), "no such layer");
    require(call.jobs >= 0 && call.jobs <= max_jobs_, "the call has too many jobs");
    if (call.jobs == 0) { return; }
    ++call_;
    const auto entered = std::chrono::steady_clock::now();
    if (narrow_timed_) { cuda_require(cudaEventRecord((*narrow_events_)[0].e, stream_.s), "cudaEventRecord"); }
    profile_mark(0);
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
    std::int32_t entries = 0, distinct = 0; // distinct: the x columns the call reads, 0 .. distinct - 1
    for (std::int32_t j = 0; j < call.jobs; ++j) {
        require(call.expert[j] >= 0 && call.expert[j] < experts, "a job names an expert the layer does not have");
        require(call.ncols[j] >= 1 && call.ncols[j] <= kJobColumns, "a job's column count is out of range");
        require(call.record[j] != nullptr, "a job has no record");
        for (std::int32_t c = 0; c < call.ncols[j]; ++c) {
            require(call.column[j][c] >= 0 && call.column[j][c] < max_columns_, "a job reads a column x does not have");
            source[entries] = call.column[j][c];
            target[entries] = j * kJobColumns + c;
            distinct        = std::max(distinct, call.column[j][c] + 1);
            ++entries;
        }
    }

    // Residency. The experts the call already finds in the cache are touched first, so that no frame given to one
    // of its misses is theirs (the cache holds at least the experts of one call).
    for (std::int32_t j = 0; j < call.jobs; ++j) {
        if (layer.frames[static_cast<std::size_t>(call.expert[j])] >= 0) {
            (void)frame_of(call.layer, call.expert[j], call.record[j], stream_.s);
        }
    }
    for (std::int32_t j = 0; j < call.jobs; ++j) { (void)frame_of(call.layer, call.expert[j], call.record[j], stream_.s); }
    std::memcpy(control_words(control_.frames), layer.frames.data(), layer.frames.size() * 4);

    // One dispatch per narrow call (ops::MoeDispatch's arrays, as offloaded_moe::plan_dispatch orders them): the
    // jobs in ascending expert id, an expert's entries in ascending order.
    struct NarrowCall {
        std::int32_t first = 0, entries = 0, jobs = 0, widest = 0; // widest: an expert's most columns
    };
    std::vector<NarrowCall> calls;
    for (std::int32_t j = 0, first = 0; j < call.jobs;) {
        NarrowCall narrow{first, 0, 0, 0};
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
            narrow.widest = std::max(narrow.widest, d.counts[e]);
        }
        *d.job_count = narrow.jobs;
        for (std::int32_t k = begin, n = 0; k < j; ++k) {
            for (std::int32_t c = 0; c < call.ncols[k]; ++c) { d.entries[cursor_[static_cast<std::size_t>(call.expert[k])]++] = n++; }
        }
        first += narrow.entries;
        calls.push_back(narrow);
    }
    profile_mark(1);
    // x and y are mapped for every device: the peer's kernels read and write them in place.
    void* x_mapped = nullptr;
    void* y_mapped = nullptr;
    cuda_require(cudaHostGetDevicePointer(&x_mapped, const_cast<std::uint16_t*>(call.x), 0), "cudaHostGetDevicePointer of x");
    cuda_require(cudaHostGetDevicePointer(&y_mapped, call.y, 0), "cudaHostGetDevicePointer of y");
    const std::int32_t words = shape_.hidden / 8;
    const std::size_t a8_scales_at = static_cast<std::size_t>(max_jobs_) * kJobColumns * static_cast<std::size_t>(shape_.hidden);
    const std::int32_t* control_mapped = nullptr; // with fused_input_: the control block as the device reads it
    if (fused_input_) {
        void* mapped = nullptr;
        cuda_require(cudaHostGetDevicePointer(&mapped, control_host_.p, 0), "cudaHostGetDevicePointer of the control block");
        control_mapped = static_cast<const std::int32_t*>(mapped);
        // The frame table and the dispatches: the rest of the block (the column planes) is read where it is.
        const ControlRanges ranges{{static_cast<int>(control_.frames / 4), static_cast<int>(control_.dispatches / 4)},
                                   {static_cast<int>(layer.frames.size()),
                                    static_cast<int>(calls.size() * dispatch_bytes_ / 4)}};
        fused_input_kernel<<<distinct + kControlCtas, kCopyThreads, static_cast<std::size_t>(entries) * 4, stream_.s>>>(
            static_cast<const uint4*>(x_mapped), control_mapped + control_.source_column / 4, entries, distinct,
            shape_.hidden, static_cast<std::int8_t*>(a8_.p),
            reinterpret_cast<float*>(static_cast<std::uint8_t*>(a8_.p) + a8_scales_at), control_mapped,
            static_cast<std::int32_t*>(control_device_.p), ranges, kControlCtas, nullptr);
        cuda_require(cudaGetLastError(), "fused input");
    } else {
        cuda_require(cudaMemcpyAsync(control_device_.p, control_host_.p, control_.dispatches + calls.size() * dispatch_bytes_,
                                     cudaMemcpyHostToDevice, stream_.s),
                     "upload of the control block");
    }
    // Entry n's column of x, source[n] (with fused_input_ its A8 cast is all the kernels read). NINFER_PEER_GATHER_ONCE=1:
    // the columns the call reads cross the link once into x_once_, and the entries take them from there (several
    // experts read the same column); else each entry reads its column across the link. The same bytes either way.
    if (!fused_input_) {
        const uint4* gather_from = static_cast<const uint4*>(x_mapped);
        if (gather_once_) {
            copy_columns_kernel<<<distinct, kCopyThreads, 0, stream_.s>>>(gather_from, nullptr,
                                                                          static_cast<uint4*>(x_once_.p), nullptr, words);
            cuda_require(cudaGetLastError(), "copy of x's columns");
            gather_from = static_cast<const uint4*>(x_once_.p);
        }
        copy_columns_kernel<<<entries, kCopyThreads, 0, stream_.s>>>(gather_from, device_words(control_.source_column),
                                                                     static_cast<uint4*>(x_.p), nullptr, words);
        cuda_require(cudaGetLastError(), "gather of x");
    }
    profile_mark(2);
    profile_mark(3); // moe_experts_narrow records it again between gate/up and down (a call without its pass: 0 gate/up)

    ops::MoeExpertSource records;
    records.format        = layer.geometry.format;
    records.precast_input = true;
    records.frame_base    = static_cast<const std::uint8_t*>(cache_.p);
    records.frames        = device_words(control_.frames);
    // Every expert of the call has a frame, so the host bank is never read; the Op only asks for an aligned address.
    records.host_records  = static_cast<const std::uint8_t*>(cache_.p);
    records.record_stride = layer.record_stride;
    records.frame_stride  = frame_stride_;
    if (narrow_registers_) { records.gate_up_variant = ops::GateUpVariant::Registers; }
    const std::size_t column = static_cast<std::size_t>(shape_.hidden) * 2;
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const NarrowCall& narrow = calls[i];
        const std::size_t at     = static_cast<std::size_t>(narrow.first) * column;
        const Tensor x(static_cast<std::uint8_t*>(x_.p) + at, DType::BF16, {shape_.hidden, narrow.entries});
        Tensor out(static_cast<std::uint8_t*>(outputs_.p) + at, DType::BF16, {shape_.hidden, narrow.entries});
        const ops::MoeDispatch dispatch =
            ops::carve_moe_dispatch(const_cast<std::int32_t*>(device_words(control_.dispatches + i * dispatch_bytes_)),
                                    max_experts_, call_entries_);
        // fused_input_: the call's entries' A8 planes, from its first entry on.
        const ops::MoeA8Input cast =
            fused_input_
                ? ops::MoeA8Input{static_cast<const std::int8_t*>(a8_.p) + static_cast<std::size_t>(narrow.first) * shape_.hidden,
                                  reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(a8_.p) + a8_scales_at) +
                                      static_cast<std::size_t>(narrow.first) * (shape_.hidden / 32)}
                : ops::MoeA8Input{};
        ops::moe_experts_narrow(shape_, x, dispatch, records, 1, narrow.jobs, workspace_.p, out, stream_.s,
                                /*wait_for_cpu=*/true, cast, narrow_fit_ ? narrow.widest : 0, gate_up_done());
    }
    profile_mark(4);

    // The target plane: with fused_input_ read where the host wrote it (it was not copied).
    copy_columns_kernel<<<entries, kCopyThreads, 0, stream_.s>>>(
        static_cast<const uint4*>(outputs_.p), nullptr, static_cast<uint4*>(y_mapped),
        fused_input_ ? control_mapped + control_.target_column / 4 : device_words(control_.target_column), words);
    cuda_require(cudaGetLastError(), "scatter of y");
    profile_mark(5);
    if (narrow_timed_) {
        cuda_require(cudaEventRecord((*narrow_events_)[1].e, stream_.s), "cudaEventRecord");
        narrow_host_ns_ += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - entered).count());
    }
    cuda_require(cudaStreamSynchronize(stream_.s), "cudaStreamSynchronize");
    add_narrow_times(narrow_timed_);
}

void Peer::add_narrow_times(bool timed) {
    if (timed) {
        float ms = 0.0F;
        cuda_require(cudaEventElapsedTime(&ms, (*narrow_events_)[0].e, (*narrow_events_)[1].e), "cudaEventElapsedTime");
        narrow_device_ns_ += static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
    }
    if (profile_) {
        for (std::size_t k = 0; k < profile_->ns.size(); ++k) {
            float ms = 0.0F;
            cuda_require(cudaEventElapsedTime(&ms, profile_->events[k].e, profile_->events[k + 1].e), "cudaEventElapsedTime");
            profile_->ns[k] += static_cast<std::uint64_t>(static_cast<double>(ms) * 1e6);
        }
        ++profile_->calls;
    }
}

void Peer::set_channel(const NinferPeerChannel& c) {
    require(c.sequence != nullptr && c.layer != nullptr && c.jobs != nullptr && c.expert != nullptr &&
                c.ncols != nullptr && c.column != nullptr && c.x != nullptr && c.y != nullptr && c.done != nullptr,
            "the channel is incomplete");
    require(reinterpret_cast<std::uintptr_t>(c.x) % 16 == 0 && reinterpret_cast<std::uintptr_t>(c.y) % 16 == 0,
            "x and y must be 16-byte aligned");
    require(shape_.hidden / 32 * ops::offloaded_moe::device::kPrecastLanes == kCopyThreads,
            "an armed answer casts a column with one block: the hidden size must be 2048");
    const LayerState& first = layers_.front();
    for (const LayerState& l : layers_) {
        require(l.geometry.format == first.geometry.format && l.record_stride == first.record_stride &&
                    static_cast<std::int32_t>(l.frames.size()) == max_experts_,
                "an armed answer needs layers of one format, one stride and one expert count");
    }
    finish_armed(true);
    const auto mapped = [](const void* host) {
        void* p = nullptr;
        cuda_require(cudaHostGetDevicePointer(&p, const_cast<void*>(host), 0), "cudaHostGetDevicePointer of the channel");
        return p;
    };
    channel_.sequence = static_cast<const std::uint32_t*>(mapped(c.sequence));
    channel_.layer    = static_cast<const std::int32_t*>(mapped(c.layer));
    channel_.jobs     = static_cast<const std::int32_t*>(mapped(c.jobs));
    channel_.expert   = static_cast<const std::int32_t*>(mapped(c.expert));
    channel_.ncols    = static_cast<const std::int32_t*>(mapped(c.ncols));
    channel_.column   = static_cast<const std::int32_t*>(mapped(c.column));
    channel_.x        = static_cast<const uint4*>(mapped(c.x));
    channel_.y        = static_cast<uint4*>(mapped(c.y));
    channel_.done     = static_cast<std::uint32_t*>(mapped(c.done));
    armed_entries_    = std::min(call_entries_, kArmedEntries);
    armed_jobs_       = std::min({armed_entries_, kArmedJobs, max_jobs_, max_experts_});
    if (!channel_set_) {
        const std::size_t cells = layers_.size() * static_cast<std::size_t>(max_experts_);
        table_                  = DeviceBlock(cells * 4, "cudaMalloc of the armed frame tables");
        table_host_             = PinnedBlock(cells * 4, "cudaHostAlloc of the armed frame tables");
        armed_host_             = PinnedBlock(kArmedHostBytes, "cudaHostAlloc of the armed block");
        plan_                   = DeviceBlock(sizeof(ArmedPlan), "cudaMalloc of the armed plan");
        cuda_require(cudaMemsetAsync(plan_.p, 0, sizeof(ArmedPlan), stream_.s), "cudaMemsetAsync of the armed plan");
        std::memset(armed_host_.p, 0, kArmedHostBytes);
        if (a8_.p == nullptr) {
            a8_ = DeviceBlock(static_cast<std::size_t>(max_jobs_) * kJobColumns * static_cast<std::size_t>(shape_.hidden) * 2,
                              "cudaMalloc of the A8 planes");
        }
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            std::copy(layers_[l].frames.begin(), layers_[l].frames.end(),
                      static_cast<std::int32_t*>(table_host_.p) + l * static_cast<std::size_t>(max_experts_));
        }
        table_dirty_.assign(layers_.size(), 1);
        channel_set_ = true;
    }
}

const volatile std::uint64_t* Peer::arm(std::uint32_t seen) {
    require(channel_set_, "no channel is named (ninfer_peer_channel)");
    finish_armed(true);
    ended_ = NinferPeerArmed{NINFER_PEER_ARMED_CANCELLED, 0, -1, 0, nullptr, nullptr, nullptr};
    // The frame tables' rows that changed since the last answer was queued.
    const auto row_bytes = static_cast<std::size_t>(max_experts_) * 4;
    for (std::size_t l = 0; l < layers_.size(); ++l) {
        if (table_dirty_[l] == 0) { continue; }
        cuda_require(cudaMemcpyAsync(static_cast<std::uint8_t*>(table_.p) + l * row_bytes,
                                     static_cast<const std::uint8_t*>(table_host_.p) + l * row_bytes, row_bytes,
                                     cudaMemcpyHostToDevice, stream_.s),
                     "upload of an armed frame table");
        table_dirty_[l] = 0;
    }
    std::uint8_t* block = armed_block();
    *reinterpret_cast<volatile std::uint64_t*>(block + kArmedState) = 0;
    *reinterpret_cast<volatile std::uint32_t*>(block + kArmedCancel) = 0;
    const auto mapped = [](void* host) {
        void* p = nullptr;
        cuda_require(cudaHostGetDevicePointer(&p, host, 0), "cudaHostGetDevicePointer of the armed block");
        return p;
    };
    auto* state  = static_cast<std::uint64_t*>(mapped(block + kArmedState));
    auto* cancel = static_cast<const std::uint32_t*>(mapped(block + kArmedCancel));
    auto* served = static_cast<std::int32_t*>(mapped(block + kArmedServed));
    auto* plan   = static_cast<ArmedPlan*>(plan_.p);
    auto* words  = static_cast<std::int32_t*>(control_device_.p);
    const ops::MoeDispatch dispatch = ops::carve_moe_dispatch(words + control_.dispatches / 4, max_experts_, call_entries_);
    const ArmedLimits limits{static_cast<int>(layers_.size()), max_experts_, max_jobs_, max_columns_, armed_entries_, armed_jobs_};
    armed_take_kernel<<<1, kArmedThreads, 0, stream_.s>>>(channel_, seen, cancel, static_cast<const std::int32_t*>(table_.p),
                                                          limits, words + control_.source_column / 4,
                                                          words + control_.target_column / 4, words + control_.frames / 4,
                                                          dispatch, plan, served);
    cuda_require(cudaGetLastError(), "armed take");
    armed_timed_ = narrow_timed_;
    if (armed_timed_) { cuda_require(cudaEventRecord((*narrow_events_)[0].e, stream_.s), "cudaEventRecord"); }
    // The profile's stages from the request's take on: nothing before (no host work), then the three of the stream.
    profile_mark(0);
    profile_mark(1);
    // The call's input (fused_input_kernel, its counts from the plan), its experts, and the answer.
    const std::size_t a8_scales_at = static_cast<std::size_t>(max_jobs_) * kJobColumns * static_cast<std::size_t>(shape_.hidden);
    auto* codes  = static_cast<std::int8_t*>(a8_.p);
    auto* scales = reinterpret_cast<float*>(static_cast<std::uint8_t*>(a8_.p) + a8_scales_at);
    fused_input_kernel<<<max_columns_, kCopyThreads, static_cast<std::size_t>(armed_entries_) * 4, stream_.s>>>(
        channel_.x, words + control_.source_column / 4, 0, 0, shape_.hidden, codes, scales, nullptr, nullptr,
        ControlRanges{{0, 0}, {0, 0}}, 0, &plan->entries);
    cuda_require(cudaGetLastError(), "armed input");
    profile_mark(2);
    profile_mark(3); // recorded again between gate/up and down, as in compute
    const LayerState& layer = layers_.front();
    ops::MoeExpertSource records;
    records.format        = layer.geometry.format;
    records.precast_input = true;
    records.frame_base    = static_cast<const std::uint8_t*>(cache_.p);
    records.frames        = words + control_.frames / 4;
    records.host_records  = static_cast<const std::uint8_t*>(cache_.p); // never read: every expert has a frame
    records.record_stride = layer.record_stride;
    records.frame_stride  = frame_stride_;
    if (narrow_registers_) { records.gate_up_variant = ops::GateUpVariant::Registers; }
    const Tensor x(x_.p, DType::BF16, {shape_.hidden, armed_entries_});
    Tensor out(outputs_.p, DType::BF16, {shape_.hidden, armed_entries_});
    ops::moe_experts_narrow(shape_, x, dispatch, records, 1, armed_jobs_, workspace_.p, out, stream_.s,
                            /*wait_for_cpu=*/true, ops::MoeA8Input{codes, scales}, kJobColumns, gate_up_done());
    profile_mark(4);
    armed_answer_kernel<<<armed_entries_, kCopyThreads, 0, stream_.s>>>(
        static_cast<const uint4*>(outputs_.p), words + control_.target_column / 4, channel_.y, shape_.hidden / 8, plan,
        channel_.done, state);
    cuda_require(cudaGetLastError(), "armed answer");
    profile_mark(5);
    if (armed_timed_) { cuda_require(cudaEventRecord((*narrow_events_)[1].e, stream_.s), "cudaEventRecord"); }
    armed_ = true;
    return reinterpret_cast<const volatile std::uint64_t*>(block + kArmedState);
}

void Peer::finish_armed(bool cancel) {
    if (!armed_) { return; }
    std::uint8_t* block = armed_block();
    if (cancel) { *reinterpret_cast<volatile std::uint32_t*>(block + kArmedCancel) = 1; }
    const auto* state = reinterpret_cast<const volatile std::uint64_t*>(block + kArmedState);
    // Cancelled, the queued work ends within microseconds, or within one narrow call when it has taken a request.
    const auto began = std::chrono::steady_clock::now();
    std::uint64_t ended = 0;
    while ((ended = *state) == 0) {
        require(!cancel || std::chrono::steady_clock::now() - began < std::chrono::seconds(10),
                "a cancelled armed answer did not end in 10 s");
    }
    armed_ = false;
    // The state word is the queued work's last write: the events after it, for the times.
    if (armed_timed_ || profile_ != nullptr) { cuda_require(cudaStreamSynchronize(stream_.s), "cudaStreamSynchronize"); }
    const auto* served = reinterpret_cast<const std::int32_t*>(block + kArmedServed);
    ended_          = NinferPeerArmed{static_cast<std::int32_t>(ended >> 32U), static_cast<std::uint32_t>(ended), served[0],
                             0, nullptr, nullptr, nullptr};
    if (ended_.outcome != NINFER_PEER_ARMED_ANSWERED) { return; }
    ended_.jobs   = served[1];
    ended_.expert = served + kServedExpert;
    ended_.ncols  = served + kServedNcols;
    ended_.column = served + kServedColumn;
    // The experts it answered, touched as ninfer_peer_compute touches them; every one has its frame.
    ++call_;
    LayerState& layer = layers_[static_cast<std::size_t>(ended_.layer)];
    for (std::int32_t j = 0; j < ended_.jobs; ++j) {
        require(layer.frames[static_cast<std::size_t>(ended_.expert[j])] >= 0, "an armed answer's expert has no frame");
        (void)frame_of(ended_.layer, ended_.expert[j], nullptr, stream_.s);
    }
    add_narrow_times(armed_timed_);
}

// The experts that ids[first, first + count) route to, held by the cache before their kernels run: the held ones
// touched first (most recently used), then, with `load`, each missing one loaded on stream `on` from its candidate's
// address or fetched into a staging buffer (two, each reused once its upload is done). The experts a range names fit
// in the cache at once (it holds every expert of a layer), so with every one of them touched first no frame given to
// a missing one belongs to an expert of the range. A call with the whole routing touches the call's experts first and
// then loads piece by piece: no load of the call displaces a record of the call.
void Peer::load_range(const NinferPeerWideCall& call, LayerState& layer, const std::vector<std::uint8_t>& named,
                      const std::vector<const std::uint8_t*>& source, std::size_t first, std::size_t count, bool load,
                      cudaStream_t on) {
    const std::int32_t experts = static_cast<std::int32_t>(layer.frames.size());
    routed_.clear();
    seen_.assign(static_cast<std::size_t>(experts), 0);
    for (std::size_t e = first; e < first + count; ++e) {
        const std::int32_t id = call.ids[e];
        require(id >= -1 && id < experts, "a wide call routes a column to an expert the layer does not have");
        if (id < 0 || seen_[static_cast<std::size_t>(id)] != 0) { continue; }
        seen_[static_cast<std::size_t>(id)] = 1;
        routed_.push_back(id);
        require(layer.frames[static_cast<std::size_t>(id)] >= 0 || named[static_cast<std::size_t>(id)] != 0,
                "a wide call routes a column to an expert the peer does not hold and the call does not name");
    }
    for (const std::int32_t id : routed_) {
        if (layer.frames[static_cast<std::size_t>(id)] >= 0) { (void)frame_of(call.layer, id, nullptr, on); }
    }
    if (!load) { return; }
    WideStreams& w = *wide_streams_;
    for (const std::int32_t id : routed_) {
        if (layer.frames[static_cast<std::size_t>(id)] >= 0) { continue; }
        const std::uint8_t* record = source[static_cast<std::size_t>(id)];
        if (record == nullptr) {
            const int slot = static_cast<int>(fetches_++ % 2);
            if (fetches_ > 2) { cuda_require(cudaEventSynchronize(w.fetched[static_cast<std::size_t>(slot)].e), "a fetched record's upload"); }
            auto* staging = static_cast<std::uint8_t*>(wide_staging_.p) + static_cast<std::size_t>(slot) * frame_stride_;
            if (call.fetch(call.context, id, staging, layer.geometry.bytes) != 0) {
                throw std::runtime_error("peer experts: the caller did not fetch a record of a wide call");
            }
            (void)frame_of(call.layer, id, staging, on);
            cuda_require(cudaEventRecord(w.fetched[static_cast<std::size_t>(slot)].e, on), "cudaEventRecord");
            continue;
        }
        (void)frame_of(call.layer, id, record, on);
    }
}

// The pinned buffer `s` is the piece's buffer set: piece - 2's upload is done.
void Peer::upload_frames(const LayerState& layer, int s) {
    auto* frames_host = static_cast<std::int32_t*>(wide_frames_host_.p) + static_cast<std::size_t>(s) * max_experts_;
    std::copy(layer.frames.begin(), layer.frames.end(), frames_host);
    cuda_require(cudaMemcpyAsync(static_cast<std::uint8_t*>(wide_block_.p) + wide_.frames, frames_host,
                                 layer.frames.size() * 4, cudaMemcpyHostToDevice, stream_.s),
                 "upload of the wide frame table");
}

void Peer::compute_wide(const NinferPeerWideCall& call, bool counted) {
    require(wide_columns_ > 0, "the peer was opened without the wide entry");
    finish_armed(true); // the stream, and the frames, are this call's from here on
    ++call_;
    require(call.layer >= 0 && call.layer < static_cast<std::int32_t>(layers_.size()), "no such layer");
    require(call.columns >= 0, "a wide call's column count is negative");
    if (call.columns == 0) { return; }
    require(call.top_k >= 1 && call.top_k <= wide_top_k_, "a wide call's top_k is out of range");
    require(call.candidates >= 0 && (call.candidates == 0 || (call.candidate != nullptr && call.record != nullptr)) &&
                call.x != nullptr && call.ids != nullptr && call.weights != nullptr && call.y != nullptr,
            "the wide call is incomplete");
    require(reinterpret_cast<std::uintptr_t>(call.x) % 16 == 0 && reinterpret_cast<std::uintptr_t>(call.y) % 16 == 0,
            "x and y must be 16-byte aligned");
    LayerState& layer          = layers_[static_cast<std::size_t>(call.layer)];
    const std::int32_t experts = static_cast<std::int32_t>(layer.frames.size());
    // Where each candidate's record comes from: its host address, or (null) the caller's fetch.
    std::vector<std::uint8_t> named(static_cast<std::size_t>(experts), 0);
    std::vector<const std::uint8_t*> source(static_cast<std::size_t>(experts), nullptr);
    for (std::int32_t c = 0; c < call.candidates; ++c) {
        require(call.candidate[c] >= 0 && call.candidate[c] < experts, "a candidate is an expert the layer does not have");
        require(call.record[c] != nullptr || call.fetch != nullptr, "a candidate has no record and the call no fetch");
        named[static_cast<std::size_t>(call.candidate[c])]  = 1;
        source[static_cast<std::size_t>(call.candidate[c])] = call.record[c];
    }
    auto* base = static_cast<std::uint8_t*>(wide_block_.p);

    ops::MoeExpertSource records;
    records.format        = layer.geometry.format;
    records.frame_base    = static_cast<const std::uint8_t*>(cache_.p);
    records.frames        = reinterpret_cast<const std::int32_t*>(base + wide_.frames);
    records.host_records  = static_cast<const std::uint8_t*>(cache_.p); // never read: every routed expert has a frame
    records.record_stride = layer.record_stride;
    records.frame_stride  = frame_stride_;

    const std::int32_t K = call.top_k, H = shape_.hidden;
    const std::size_t column = static_cast<std::size_t>(H) * 2;
    WideStreams& w           = *wide_streams_;
    std::int32_t last        = 0; // the buffer set of the last piece
    // A stage boundary, when the caller asked for the times.
    const auto mark = [&](const TimedEvent& event, cudaStream_t on) {
        if (call.times != nullptr) { cuda_require(cudaEventRecord(event.e, on), "cudaEventRecord"); }
    };
    const std::uint64_t loaded = loaded_, evicted = evicted_;
    // With the whole routing (version 5), every piece's records go up first, on the load stream, in the order the
    // pieces use them: each piece's experts wait for its event alone, so the loads run beside the columns' arrival
    // and the earlier pieces' experts. The previous call's kernels are done (it waited for its last download), so a
    // displaced record is read by no kernel; the frame table, final at once, goes up before the first piece's.
    const bool whole = call.routed != nullptr;
    if (whole) {
        if (call.routed(call.context) != 0) {
            throw std::runtime_error("peer experts: the caller's routing of a wide call did not arrive");
        }
        const auto total = static_cast<std::size_t>(call.columns) * static_cast<std::size_t>(K);
        load_range(call, layer, named, source, 0, total, /*load=*/false, w.load.s);
        for (std::int32_t piece = 0, a = 0; a < call.columns; ++piece) {
            const std::int32_t b = moe::peer_wide::piece_end(a, call.columns, wide_columns_);
            load_range(call, layer, named, source, static_cast<std::size_t>(a) * static_cast<std::size_t>(K),
                       static_cast<std::size_t>(b - a) * static_cast<std::size_t>(K), /*load=*/true, w.load.s);
            if (w.loads.size() <= static_cast<std::size_t>(piece)) { w.loads.push_back(std::make_unique<Event>()); }
            cuda_require(cudaEventRecord(w.loads[static_cast<std::size_t>(piece)]->e, w.load.s), "cudaEventRecord");
            a = b;
        }
        upload_frames(layer, 0);
    }
    for (std::int32_t piece = 0, a = 0; a < call.columns; ++piece) {
        const std::int32_t b = moe::peer_wide::piece_end(a, call.columns, wide_columns_), n = b - a;
        const int s          = piece % 2;
        // Buffer set s was piece - 2's, whose download the previous iteration waited for.
        if (call.ready != nullptr && call.ready(call.context, b) != 0) {
            throw std::runtime_error("peer experts: the caller's columns of a wide call did not arrive");
        }
        const std::size_t first = static_cast<std::size_t>(a) * static_cast<std::size_t>(K);
        const std::size_t count = static_cast<std::size_t>(n) * static_cast<std::size_t>(K);
        StageEvents& stage      = w.stage[static_cast<std::size_t>(s)];
        mark(stage.ld0, stream_.s);
        if (whole) {
            cuda_require(cudaStreamWaitEvent(stream_.s, w.loads[static_cast<std::size_t>(piece)]->e, 0),
                         "cudaStreamWaitEvent");
        } else {
            // Each piece's records once it is ready, on stream_ after the previous piece's kernels: no upload
            // overwrites a frame they still read.
            load_range(call, layer, named, source, first, count, /*load=*/true, stream_.s);
            upload_frames(layer, s);
        }
        mark(stage.ld1, stream_.s);
        auto* x  = base + wide_.x[s];
        auto* id = base + wide_.ids[s];
        auto* wt = base + wide_.weights[s];
        auto* y  = base + wide_.y[s];
        if (piece == 0) { mark(w.begin, w.in.s); }
        mark(stage.up0, w.in.s);
        cuda_require(cudaMemcpyAsync(x, call.x + static_cast<std::size_t>(a) * H, static_cast<std::size_t>(n) * column,
                                     cudaMemcpyHostToDevice, w.in.s),
                     "upload of a wide piece's x");
        cuda_require(cudaMemcpyAsync(id, call.ids + first, count * 4, cudaMemcpyHostToDevice, w.in.s),
                     "upload of a wide piece's ids");
        cuda_require(cudaMemcpyAsync(wt, call.weights + first, count * 4, cudaMemcpyHostToDevice, w.in.s),
                     "upload of a wide piece's weights");
        mark(stage.up1, w.in.s);
        cuda_require(cudaEventRecord(w.landed[s].e, w.in.s), "cudaEventRecord");

        cuda_require(cudaStreamWaitEvent(stream_.s, w.landed[s].e, 0), "cudaStreamWaitEvent");
        mark(stage.c0, stream_.s);
        // moe_dispatch reads the ids alone: the primary's slots (-1) are not dispatched.
        ops::MoeRouting routing{Tensor(id, DType::I32, {K, n}), Tensor(wt, DType::FP32, {K, n}), Tensor{}};
        ops::MoeDispatch dispatch = ops::carve_moe_dispatch(base + wide_.dispatch, experts, K * n);
        ops::moe_dispatch(routing, experts, dispatch, nullptr, stream_.s);
        mark(stage.c1, stream_.s);
        Tensor outputs(base + wide_.outputs, DType::BF16, {H, K * n});
        const Tensor xt(x, DType::BF16, {H, n});
        ops::moe_experts_narrow(shape_, xt, dispatch, records, K, std::min(experts, K * n), base + wide_.workspace,
                                outputs, stream_.s);
        mark(stage.c2, stream_.s);
        wide_sums_kernel<<<n, kCopyThreads, 0, stream_.s>>>(static_cast<const __nv_bfloat16*>(outputs.data),
                                                            reinterpret_cast<const std::int32_t*>(id),
                                                            reinterpret_cast<const float*>(wt), H, K,
                                                            reinterpret_cast<__nv_bfloat16*>(y));
        cuda_require(cudaGetLastError(), "a wide piece's sums");
        mark(stage.c3, stream_.s);
        cuda_require(cudaEventRecord(w.computed[s].e, stream_.s), "cudaEventRecord");

        cuda_require(cudaStreamWaitEvent(w.out.s, w.computed[s].e, 0), "cudaStreamWaitEvent");
        mark(stage.d0, w.out.s);
        cuda_require(cudaMemcpyAsync(call.y + static_cast<std::size_t>(a) * H, y, static_cast<std::size_t>(n) * column,
                                     cudaMemcpyDeviceToHost, w.out.s),
                     "download of a wide piece's sums");
        mark(stage.d1, w.out.s);
        cuda_require(cudaEventRecord(w.copied[s].e, w.out.s), "cudaEventRecord");
        // The previous piece's sums are in y once its download is done: tell the caller, and free its buffer set.
        if (piece > 0) {
            cuda_require(cudaEventSynchronize(w.copied[1 - s].e), "the download of a wide piece");
            if (call.times != nullptr) { add_stage_times(*call.times, w.stage[static_cast<std::size_t>(1 - s)]); }
            if (call.written != nullptr) { call.written(call.context, a); }
        }
        last = s;
        a    = b;
    }
    cuda_require(cudaEventSynchronize(w.copied[last].e), "the download of a wide piece");
    if (call.times != nullptr) {
        add_stage_times(*call.times, w.stage[static_cast<std::size_t>(last)]);
        call.times->span_ms += elapsed_ms(w.begin, w.stage[static_cast<std::size_t>(last)].d1);
        if (counted) {
            call.times->loaded += loaded_ - loaded;
            call.times->evicted += evicted_ - evicted;
        }
    }
    if (call.written != nullptr) { call.written(call.context, call.columns); }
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
    std::uint32_t version = 0; // the opener's interface version: what its structures hold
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
        require(config->abi_version >= 1 && config->abi_version <= NINFER_PEER_ABI_VERSION,
                "the caller was built for another version of the interface");
        // A version 1 configuration ends before the wide entry's fields: read only its own, the rest stays zero.
        NinferPeerConfig whole{};
        std::memcpy(&whole, config, config->abi_version == 1 ? offsetof(NinferPeerConfig, wide_columns) : sizeof(whole));
        auto handle     = std::make_unique<NinferPeer>();
        handle->device  = whole.device;
        handle->version = config->abi_version;
        {
            const DeviceScope scope(whole.device);
            handle->peer = std::make_unique<Peer>(whole);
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

int ninfer_peer_compute_wide(NinferPeer* peer, const NinferPeerWideCall* call) {
    if (peer == nullptr || peer->failed) { return 1; }
    const int result = guarded(peer->error, [&] {
        require(call != nullptr, "ninfer_peer_compute_wide needs a call");
        // An earlier caller's call ends before the fields of later versions (version 2 before `fetch`, 3 before
        // `times`, 4 before `routed`): read only its own, the rest stays null. Its times end before the counts.
        NinferPeerWideCall whole{};
        const std::size_t own = peer->version < 3   ? offsetof(NinferPeerWideCall, fetch)
                                : peer->version < 4 ? offsetof(NinferPeerWideCall, times)
                                : peer->version < 5 ? offsetof(NinferPeerWideCall, routed)
                                                    : sizeof(whole);
        std::memcpy(&whole, call, own);
        const DeviceScope scope(peer->device);
        peer->peer->compute_wide(whole, peer->version >= 5);
    });
    if (result != 0) { peer->failed = true; }
    return result;
}

int ninfer_peer_records(const NinferPeer* peer, uint64_t* loaded, uint64_t* evicted) {
    if (peer == nullptr || peer->failed || loaded == nullptr || evicted == nullptr) { return 1; }
    *loaded  = peer->peer->loaded();
    *evicted = peer->peer->evicted();
    return 0;
}

int ninfer_peer_primary(NinferPeer* peer, const int32_t* table, int32_t stride) {
    if (peer == nullptr || peer->failed) { return 1; }
    return guarded(peer->error, [&] { peer->peer->set_primary(table, stride); });
}

int ninfer_peer_narrow_timing(NinferPeer* peer, int enable, uint64_t* host_ns, uint64_t* device_ns) {
    if (peer == nullptr || peer->failed) { return 1; }
    return guarded(peer->error, [&] {
        const DeviceScope scope(peer->device); // the events are the peer's
        peer->peer->narrow_timing(enable != 0, host_ns, device_ns);
    });
}

int ninfer_peer_narrow_profile(const NinferPeer* peer, uint64_t* calls, uint64_t* ns) {
    if (peer == nullptr || peer->failed || calls == nullptr || ns == nullptr) { return 1; }
    peer->peer->narrow_profile(calls, ns);
    return 0;
}

int ninfer_peer_channel(NinferPeer* peer, const NinferPeerChannel* channel) {
    if (peer == nullptr || peer->failed) { return 1; }
    const int result = guarded(peer->error, [&] {
        require(channel != nullptr, "ninfer_peer_channel needs a channel");
        require(peer->version >= 9, "the armed entry needs a version 9 caller");
        const DeviceScope scope(peer->device);
        peer->peer->set_channel(*channel);
    });
    if (result != 0) { peer->failed = true; }
    return result;
}

int ninfer_peer_arm(NinferPeer* peer, uint32_t seen, const volatile uint64_t** state) {
    if (peer == nullptr || peer->failed) { return 1; }
    const int result = guarded(peer->error, [&] {
        require(state != nullptr, "ninfer_peer_arm needs a place for the state word");
        const DeviceScope scope(peer->device);
        *state = peer->peer->arm(seen);
    });
    if (result != 0) { peer->failed = true; }
    return result;
}

int ninfer_peer_armed_end(NinferPeer* peer, NinferPeerArmed* out) {
    if (peer == nullptr || peer->failed) { return 1; }
    const int result = guarded(peer->error, [&] {
        require(out != nullptr, "ninfer_peer_armed_end needs a result");
        const DeviceScope scope(peer->device);
        *out = peer->peer->armed_end();
    });
    if (result != 0) { peer->failed = true; }
    return result;
}

int ninfer_peer_disarm(NinferPeer* peer, NinferPeerArmed* out) {
    if (peer == nullptr || peer->failed) { return 1; }
    const int result = guarded(peer->error, [&] {
        const DeviceScope scope(peer->device);
        const NinferPeerArmed ended = peer->peer->disarm();
        if (out != nullptr) { *out = ended; }
    });
    if (result != 0) { peer->failed = true; }
    return result;
}

int ninfer_peer_close(NinferPeer* peer) {
    if (peer == nullptr) { return 0; }
    const std::unique_ptr<NinferPeer> owned(peer);
    return guarded(g_open_error, [&] {
        const DeviceScope scope(owned->device);
        // Nothing may still read the buffers when they are freed: a queued armed answer is cancelled first.
        owned->peer->cancel_armed();
        (void)cudaDeviceSynchronize();
        owned->peer.reset();
    });
}

const char* ninfer_peer_error(const NinferPeer* peer) { return peer != nullptr ? peer->error.c_str() : g_open_error.c_str(); }

} // extern "C"
