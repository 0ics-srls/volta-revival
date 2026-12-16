#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The C interface of libninfer_peer_experts.so: the routed experts of an offloaded sparse MoE computed on a second
// GPU (the peer) instead of the CPU. Every build makes the library for its own CUDA architecture, and the engine of
// the other architecture opens it with dlopen: the kernels of one architecture then run on the card they were built
// for, inside a process whose own kernels were built for the other card. The library exports these five functions
// and nothing else.
//
// A call is one request of the CPU miss channel (offloaded_moe::MissRequest): jobs of one expert and one to eight
// columns of x each. The peer keeps the records it has been asked for in its own memory, within the configured
// budget, and computes them with the engine's narrow expert kernels (ops::moe_experts_narrow), so y holds the bits
// offloaded_moe::CpuMissService writes for the same request.
//
// Version 2 adds the wide entry (ninfer_peer_compute_wide, NINFER_PEER_PREFILL): a prefill layer call's columns
// whose routed experts the primary does not hold, with their routing; the peer returns one routing-weighted sum of
// its experts' outputs per column. It computes them through ops::moe_experts_narrow at the call's width, so on an
// sm_70 peer pieces of 64 columns or more take the FP16 tensor-core kernels (expert_hmma_sm70.h): not the canonical
// bits, their last bits differ. A version 1 caller still opens the library and uses the narrow entry as before.
//
// Version 3 lets a wide call name experts whose records have no host copy (the primary's VRAM holds them alone):
// their record address is null, and the library asks the caller's fetch callback to write the record into a buffer
// of its own when it needs to load one. A wide call loads, piece by piece, only the experts the piece routes to that
// the peer does not hold. A version 2 caller's wide call ends before `fetch`, which the library then does not read.
//
// Version 4 lets a wide call ask for the device time of each of its stages on the peer (NinferPeerWideTimes), read
// from timing events on the library's streams. A version 3 caller's wide call ends before `times`.
//
// Version 5 lets a wide call give the whole routing first (`routed`): the library then loads every record the call
// needs on a stream of its own, piece by piece in the order the pieces use them, while the columns still arrive and
// the earlier pieces' experts run. Its NinferPeerWideTimes also count the records loaded and the ones they displaced.
// A version 4 caller's call ends before `routed`, and its times before `loaded`.
//
// Version 6 adds ninfer_peer_records (the records every call so far loaded); calls and configuration are version 5's.
//
// Version 7 adds ninfer_peer_primary: the primary's residency, which the cache consults when it must evict.
//
// Version 8 adds ninfer_peer_narrow_timing: the narrow calls' host and device time.
//
// Every function returns 0 when it succeeded. ninfer_peer_error gives the text of the last failure of a peer, or,
// with a null peer, of the calling thread's last failed ninfer_peer_open. A peer is used by one thread at a time.
// Each function makes the peer's device current for its duration and puts the caller's device back.

#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#    define NINFER_PEER_API __attribute__((visibility("default")))
#else
#    define NINFER_PEER_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define NINFER_PEER_ABI_VERSION 8U
// Columns of one job (offloaded_moe::kMaxColumns): a wider job takes several jobs of the same expert.
#define NINFER_PEER_JOB_COLUMNS 8
// Routed experts per column of a wide call, at most (ops::moe_route's top_k bound).
#define NINFER_PEER_MAX_TOP_K 16

typedef struct NinferPeer NinferPeer;

typedef struct NinferPeerLayer {
    uint64_t record_stride; // bytes between the host's records of this layer, at least the format's record bytes
    uint32_t format;        // ninfer::QType of the layer's expert records (a ggml_expert_record_v1 format)
    int32_t experts;        // experts of the layer
} NinferPeerLayer;

typedef struct NinferPeerConfig {
    uint32_t abi_version; // NINFER_PEER_ABI_VERSION
    int32_t device;       // CUDA ordinal of the peer in the calling process
    int32_t hidden;       // the expert shape (offloaded_moe::MoeShape); Qwen4-35B-A3B: 2048, 512
    int32_t intermediate;
    int32_t layers;
    int32_t max_jobs;    // jobs of one call, as offloaded_moe::CpuMissService::Options::max_jobs
    int32_t max_columns; // x columns of one call, as its max_columns
    const NinferPeerLayer* layer; // [layers]
    uint64_t vram_bytes;          // budget of the peer's expert cache; it must hold max_jobs records
    // Version 2 (a version 1 caller's configuration ends above; the library reads only what its version has).
    // The wide entry: the columns the peer computes at a time (its buffers' width; a call of more columns is
    // computed in pieces of this many), and the routed experts per column. wide_columns 0 leaves the entry out;
    // otherwise the budget must also hold every expert of a layer.
    int32_t wide_columns;
    int32_t wide_top_k; // 1..NINFER_PEER_MAX_TOP_K
} NinferPeerConfig;

typedef struct NinferPeerCall {
    int32_t layer;
    int32_t jobs;
    const int32_t* expert;                            // [jobs] expert of each job
    const int32_t* ncols;                             // [jobs] its columns, 1..NINFER_PEER_JOB_COLUMNS
    const int32_t (*column)[NINFER_PEER_JOB_COLUMNS]; // [jobs] the x column of each of the job's columns
    const uint8_t* const* record;                     // [jobs] host address of each expert's record
    // Pinned host memory mapped for every device (cudaHostAllocMapped | cudaHostAllocPortable), 16-byte aligned.
    const uint16_t* x; // BF16 [hidden, max_columns]: column k at x + k * hidden
    uint16_t* y;       // BF16 [hidden, jobs * 8]: job j's column c at y + (j * 8 + c) * hidden
} NinferPeerCall;

// Version 4: a wide call's stages on the peer's clock, each summed over the call's pieces (milliseconds). Upload and
// download are the copies of x, ids and weights in and of the sums out; load the records copied into the cache and
// the frame table; dispatch, experts and combine (the weighted sums) the kernels. span runs from the first
// upload's start to the last download's end: the stages overlap across pieces, so span is below their sum. With
// `routed` (version 5) the records are copied on a stream of their own, and load is the time the experts' stream
// waited for them.
// Version 5: the records the call copied into the cache, and of them those that took the frame of another record.
typedef struct NinferPeerWideTimes {
    double upload_ms, load_ms, dispatch_ms, experts_ms, combine_ms, download_ms, span_ms;
    uint64_t loaded, evicted;
} NinferPeerWideTimes;

// One layer of a wide prefill call (version 2). Column t's sum is
//   y[:, t] = bf16(sum over slots i with ids[i, t] >= 0, in slot order, of weights[i, t] * Expert_{ids[i, t]}(x[:, t]))
// with an FP32 fma chain (ops::moe_combine's), each expert's output BF16 as ops::moe_experts_narrow gives it. A slot
// whose id is -1 is computed elsewhere and adds nothing. Every id >= 0 must be a candidate or an expert the peer
// already holds. Before a piece's experts run, the library loads the records of the experts the piece routes to that
// it does not hold (the distinct experts of a piece always fit: the budget holds every expert of a layer; others leave
// the cache, least recently used first), from the candidate's record address, or, where that is null (version 3),
// through fetch(context, expert, destination, bytes): the caller writes the record's `bytes` bytes to `destination`
// (pinned memory of the library's) and returns 0 (nonzero fails the call).
//
// The library reads x, ids and weights and writes y a piece of wide_columns columns at a time, pipelined: the next
// piece's upload runs beside the current piece's experts and the previous piece's download. The two callbacks let
// the caller stream the columns in and out: ready(context, end) is called before the library reads any of columns
// [0, end) and returns 0 once they are in place (nonzero fails the call); written(context, end) is called once
// columns [0, end) of y are written. The ends ascend and the last is `columns`. Either callback may be null. They
// run on the calling thread, between the library's CUDA calls, with the peer's device current: a callback that works
// on another device (the library may share the caller's CUDA runtime, and so its current device) makes that device
// current and puts the peer's back before it returns.
typedef struct NinferPeerWideCall {
    int32_t layer;
    int32_t columns;    // 0 or more
    int32_t top_k;      // 1..the configuration's wide_top_k
    int32_t candidates; // experts the call may name that the peer may not hold yet
    const int32_t* candidate;      // [candidates] expert ids, distinct
    // [candidates] host address of each one's record (pinned for a fast copy); version 3: null for one to fetch
    const uint8_t* const* record;
    // Pinned host memory (cudaHostAllocPortable), 16-byte aligned.
    const uint16_t* x;    // BF16 [hidden, columns]
    const int32_t* ids;   // I32 [top_k, columns]: column t's slot i at ids[t * top_k + i]
    const float* weights; // FP32 [top_k, columns], the same layout
    uint16_t* y;          // BF16 [hidden, columns]
    void* context;
    int (*ready)(void* context, int32_t end);
    void (*written)(void* context, int32_t end);
    // Version 3: required when a record address is null.
    int (*fetch)(void* context, int32_t expert, void* destination, uint64_t bytes);
    // Version 4, optional: the library adds the call's stage times to it.
    NinferPeerWideTimes* times;
    // Version 5, optional: called once, before the first ready(), it returns 0 once every column's ids and weights
    // are in place (nonzero fails the call). The library then reads the whole routing at once and loads the call's
    // records ahead of its pieces; without it, each piece's records are loaded once the piece is ready.
    int (*routed)(void* context);
} NinferPeerWideCall;

// Allocates the peer's cache and buffers on `config->device`. *out is set only on success.
NINFER_PEER_API int ninfer_peer_open(const NinferPeerConfig* config, NinferPeer** out);
// Computes every job of `call` and returns once y is written. A record is copied from its host address the first
// time its expert is asked for; past the budget the least recently used expert gives up its place.
NINFER_PEER_API int ninfer_peer_compute(NinferPeer* peer, const NinferPeerCall* call);
// Version 2: computes every column of a wide call and returns once y is written. A piece's missing records are
// copied to the peer before its experts run (from their host address, or through fetch). Refused by a peer opened
// without the wide entry (wide_columns 0, or a version 1 configuration).
NINFER_PEER_API int ninfer_peer_compute_wide(NinferPeer* peer, const NinferPeerWideCall* call);
// Frees the peer; a null peer is accepted.
// Version 6: the records copied into the peer's cache since it was opened, by calls of either kind, and of them those
// that took the frame of another record. Host counters: it calls no CUDA function and changes nothing.
NINFER_PEER_API int ninfer_peer_records(const NinferPeer* peer, uint64_t* loaded, uint64_t* evicted);

// Version 7: the primary's residency, host memory the caller keeps alive and updates as it likes: expert e of layer l
// is held by the primary when table[l * stride + e] >= 0. A record must leave the cache to make room: the least
// recently used of the ones the primary holds (which its narrow calls do not ask for) goes first, among the least
// recently used frames, and never a record of the running call; else the least recently used one. Null (the default)
// clears it. Where the records sit changes, never what a call computes. Not while a call runs on another thread.
NINFER_PEER_API int ninfer_peer_primary(NinferPeer* peer, const int32_t* table, int32_t stride);

// Version 8: with `enable` nonzero, each narrow call from now on is timed (two timing events on the peer's stream):
// host_ns sums the time from the call's entry to its last enqueue (residency, the control block, the launches), and
// device_ns the peer's stream from its first copy to its last kernel. Zero stops the timing; either way the sums so
// far are written where the pointers are not null. Not while a call runs on another thread.
NINFER_PEER_API int ninfer_peer_narrow_timing(NinferPeer* peer, int enable, uint64_t* host_ns, uint64_t* device_ns);

NINFER_PEER_API int ninfer_peer_close(NinferPeer* peer);
NINFER_PEER_API const char* ninfer_peer_error(const NinferPeer* peer);

#ifdef __cplusplus
} // extern "C"
#endif
