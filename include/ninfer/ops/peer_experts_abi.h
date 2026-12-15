#pragma once

// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// The C interface of libninfer_peer_experts.so: the routed experts of an offloaded sparse MoE computed on a second
// GPU (the peer) instead of the CPU. Every build makes the library for its own CUDA architecture, and the engine of
// the other architecture opens it with dlopen: the kernels of one architecture then run on the card they were built
// for, inside a process whose own kernels were built for the other card. The library exports these four functions
// and nothing else.
//
// A call is one request of the CPU miss channel (offloaded_moe::MissRequest): jobs of one expert and one to eight
// columns of x each. The peer keeps the records it has been asked for in its own memory, within the configured
// budget, and computes them with the engine's narrow expert kernels (ops::moe_experts_narrow), so y holds the bits
// offloaded_moe::CpuMissService writes for the same request.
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

#define NINFER_PEER_ABI_VERSION 1U
// Columns of one job (offloaded_moe::kMaxColumns): a wider job takes several jobs of the same expert.
#define NINFER_PEER_JOB_COLUMNS 8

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

// Allocates the peer's cache and buffers on `config->device`. *out is set only on success.
NINFER_PEER_API int ninfer_peer_open(const NinferPeerConfig* config, NinferPeer** out);
// Computes every job of `call` and returns once y is written. A record is copied from its host address the first
// time its expert is asked for; past the budget the least recently used expert gives up its place.
NINFER_PEER_API int ninfer_peer_compute(NinferPeer* peer, const NinferPeerCall* call);
// Frees the peer; a null peer is accepted.
NINFER_PEER_API int ninfer_peer_close(NinferPeer* peer);
NINFER_PEER_API const char* ninfer_peer_error(const NinferPeer* peer);

#ifdef __cplusplus
} // extern "C"
#endif
