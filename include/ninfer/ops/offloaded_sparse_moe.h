#pragma once

// Adapted from Infernix a3edb450 include/infernix/ops/offloaded_sparse_moe.h (Apache-2.0).
// Modified for NInfer-3090: GGML expert records (twelve text record formats and the MTP drafter's,
// canonical A8 arithmetic) instead of NVFP4 records with per-expert scales; an exact wide route (Infernix's W4A16 contract,
// not its W4A4 one, which only met an FP64 bound); the SSD tier, fetch channel, landing, streamed
// records, overlap/fork streams and L2 warming are not part of this contract (prefill streaming lives
// in the model, which publishes streamed records as resident frames).

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::ops {

/**
 * Op: offloaded sparse MoE over GGML expert records (moe_route, moe_dispatch, moe_experts,
 *     moe_combine).
 *
 * Math / indexing:
 *   For each column t of x [H, T], with router logits L [E + 1, T] (the E router rows, then the
 *   shared-expert gate row) computed by the caller in FP32:
 *
 *     ids[:, t]     = the top_k experts by L[0:E, t], larger first; at an exact tie the lower id
 *     w[i, t]       = exp(L[ids_i, t] - m) / sum_j exp(L[ids_j, t] - m), m = L[ids_0, t]
 *                     (the softmax over all E renormalized over the selected ones)
 *     s[t]          = sigmoid(L[E, t])
 *     y_i[:, t]     = Expert_{ids_i}(x[:, t])                                   (moe_experts)
 *     out[:, t]     = bf16(sum_i w[i, t] * y_i[:, t] + s[t] * shared[:, t])      (moe_combine)
 *
 *   Expert_e(x) for the record of expert e, with gate G and up U [I, H] and down D [H, I] (the
 *   record's parts, tensor-formats.md Section 3.6):
 *
 *     xq     = A8(x)                         per 32-value group (canonical A8 cast below)
 *     g_r    = rowdot(G_r, xq),  u_r = rowdot(U_r, xq)       FP32, r < I
 *     h_r    = SiLU(g_r) * u_r                                FP32 (canonical SiLU)
 *     hq     = A8(h)
 *     y_r    = bf16(rowdot(D_r, hq)),                         r < H
 *
 *   A8 and rowdot are the canonical A8 arithmetic of src/ops/common/canonical_ggml.h, stated here
 *   because they are semantic: A8 of a group v[0..32) is a = max |v_j|, d = a / 127 and
 *   q_j = clamp(rint(v_j * (127 / a)), -127, 127) (FP32 operations, ties to even, q = 0 and d = 0
 *   when a = 0; a group with a < 2^-100 first scales a and v by 2^100, which is exact, so 127 / a
 *   stays finite). rowdot sums, per 32-value sub-block s, the exact integer product P_s of the
 *   block's integer weights and the codes, scaled by the block's FP32 scale times d_s, into 32 lane
 *   partials by sub-block index modulo 32 with one fma each, in ascending s, then adds the
 *   partials pairwise at distances 16, 8, 4, 2, 1. SiLU is canon::silu_c.
 *
 * Logical shapes:
 *   H = 2560 hidden, I = 640 intermediate, E <= 512 experts (dispatch: E <= 1024), 1 <= top_k <= 16,
 *   T >= 1 columns. Expert outputs are BF16 [H, top_k * T]: column t * top_k + i holds y_i[:, t].
 *
 * Supported domain:
 *   Records in layout ggml_expert_record_v1 at [E, 2560, 640] (storage-layouts.md Section 7) of one
 *   of the twelve text formats: gate/up IQ2_S, IQ2_XXS or IQ1_M with Q2_0 down (the IQ2_XS pack),
 *   and the further pairs of the GSQ-RCO IQ3_XXS and IQ3_S packs: GGML_REC_IQ2_XS_Q2_0,
 *   GGML_REC_IQ2_XS_IQ4_NL, GGML_REC_IQ2_XXS_IQ4_NL, GGML_REC_IQ2_S_IQ4_NL, GGML_REC_IQ3_XXS_Q2_0,
 *   GGML_REC_IQ3_XXS_IQ4_NL, GGML_REC_IQ3_S_Q2_0, GGML_REC_IQ3_S_IQ4_NL, GGML_REC_IQ4_XS_IQ4_NL
 *   (record_geometry refuses any other format; a call takes one format). One record per expert,
 *   gate, up and down at the layout's part offsets. Expert e's record is read from the device frame
 *   frame_base + frames[e] * frame_stride (record_stride when frame_stride is zero) when
 *   frames[e] >= 0, else from the pinned, mapped host bank host_records + e * record_stride (or,
 *   with MoeExpertSource::host_slots, the host address the expert's entry in that table names),
 *   zero-copy or first copied to a staging slot, or it is computed by the host
 *   (MoeCpuChannel). Every positive T; an expert with any number of columns.
 *   GGML_REC_Q2_0_Q2_0 (the MTP drafter's Q2_0 gate/up and down) is supported on the narrow route
 *   only: an expert of such a call takes at most offloaded_moe::kMaxColumns columns.
 *   The K-quant pairs of Qwen4-35B-A3B's UD-Q4_K_XL build (GGML_REC_Q4_K_Q5_K, GGML_REC_Q5_K_Q6_K,
 *   GGML_REC_Q4_K_Q6_K, GGML_REC_Q5_K_Q5_K) are served at kQwen4A3bShape ([E, 2048, 512]) only, on
 *   the shape-aware route (record_geometry(format, shape), moe_experts_narrow, or moe_experts with
 *   x.ne[0] == 2048); record_geometry(format) without a shape refuses them. So are the pairs of Unsloth's
 *   other Qwen4-35B-A3B mixes, whose downs are IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K or Q6_K blocks
 *   (GGML_REC_IQ2_S_IQ3_XXS, GGML_REC_IQ2_S_IQ3_S, GGML_REC_IQ3_XXS_IQ3_S, GGML_REC_IQ3_XXS_IQ4_XS,
 *   GGML_REC_IQ3_S_IQ4_XS, GGML_REC_IQ3_S_Q4_K, GGML_REC_IQ4_XS_Q4_K, GGML_REC_Q4_K_Q4_K,
 *   GGML_REC_IQ4_XS_Q5_K, GGML_REC_Q6_K_Q6_K).
 *
 * Numeric:
 *   moe_experts is exact under its arithmetic: every output bit depends only on the record and the
 *   column's x. Where a record lives (device frame, staging slot, zero-copy host read, CPU-served),
 *   the staging pass, T and the other columns of the call, the CPU ISA and worker count change no
 *   bit; the CPU expert engine (offloaded_moe::expert_forward_cpu) returns the same bits. Its FP64
 *   oracle evaluates the formula over the exactly decoded record and the A8-cast activations.
 *   Routing logits stay FP32; ids are exact given the logits, ties to the lower id. The routing
 *   weights, the shared gate and the combine are FP32 evaluations (their oracle is the formula in
 *   FP64). Non-finite activations give NaN outputs (canonical 0x7FC0) or unspecified routing.
 *
 * Effects:
 *   moe_route writes routing; moe_dispatch writes the dispatch arrays; moe_experts writes outputs
 *   (every column of a routed entry) and its workspace; moe_combine writes y. The source's error
 *   word (when set) receives layer << 16 | code when a CPU-served call's host stops answering.
 *   No input aliases an output.
 *
 * Workspace:
 *   moe_dispatch: caller-owned device arrays of moe_dispatch_bytes(). moe_experts: caller-owned
 *   device scratch of moe_experts_workspace_bytes(max_jobs, entries, columns, precast_input),
 *   reserved from the call until its outputs are placed (moe_experts_cpu_wait for wait_for_cpu ==
 *   false); with source.precast_input it also holds the call's A8-cast x. Staging slots are
 *   caller-owned device scratch of the call, shared by every layer.
 *
 * Execution:
 *   Every call is enqueued on `stream` without host synchronization; none allocates device memory.
 *   A call with CPU-served misses publishes a request in mapped memory and spins on the device for
 *   the answer of the offloaded_moe::CpuMissService that owns the channel.
 */

namespace offloaded_moe {

inline constexpr int kHidden       = 2560;
inline constexpr int kIntermediate = 640;
inline constexpr int kMaxColumns   = 8; // columns of one CPU-served expert (one request slot)
// The widest job a channel may hand the CPU (MoeCpuChannel::max_job_columns): a job of w > 8
// columns takes ceil(w / 8) consecutive request slots of the same expert, 8 columns each and the
// last the rest. Every column's output is the same bits in any grouping.
inline constexpr int kMaxCpuSplitColumns = 256;

inline constexpr int kMaxCpuJobs        = 512;  // CPU-served experts per layer call
// Columns of a CPU-served call: a Qwen3.8-Flash-Next wide prefill call's 8192. cpu_plan_kernel holds
// two shorts per column in static shared memory (32 KiB at 8192, within the 48 KiB limit).
inline constexpr int kMaxCpuCallColumns = 8192;

// Device-detected failure code of a call's error word (layer << 16 | code). Host-reported failures
// carry an errno value, all below 0x8000.
inline constexpr std::uint32_t kErrorHostSilent = 0xFF02; // a heartbeat stopped during a wait
// A wait gives up when the host's heartbeat has not changed for this long (GPU time).
inline constexpr std::uint64_t kHeartbeatTimeoutNs = 1000000000ULL;

// The mapped-memory request through which the GPU hands a layer call's CPU-served misses to the
// host (CpuMissService). Written by the device: every field, a system-scope fence, then `sequence`
// (never 0). The host answers by writing the same value to the channel's done word after every
// output is written.
struct alignas(64) MissRequest {
    std::uint32_t sequence;
    std::int32_t layer;
    std::int32_t jobs;
    std::int32_t reserved;
    std::int32_t expert[kMaxCpuJobs];
    std::int32_t ncols[kMaxCpuJobs];
    std::int32_t column[kMaxCpuJobs][kMaxColumns]; // compacted x column of each of the job's columns
};

// Where the parts of a record of `format` lie (ggml_expert_record_v1 at [E, 2560, 640]).
struct RecordGeometry {
    QType format       = QType::BF16;
    QType gate_up      = QType::BF16; // block format of gate and up
    QType down         = QType::BF16; // block format of down
    std::uint64_t up_offset         = 0; // byte offset of up (gate is at 0)
    std::uint64_t down_offset       = 0; // byte offset of down
    std::uint64_t bytes             = 0; // record bytes (the minimum record_stride)
    std::uint64_t gate_up_row_bytes = 0;
    std::uint64_t down_row_bytes    = 0;
    // The bank's expert shape (record_geometry(format, shape)): gate/up rows have `hidden` values, down rows
    // `intermediate`. record_geometry(format) gives [2560, 640].
    std::int32_t hidden       = kHidden;
    std::int32_t intermediate = kIntermediate;
};

// Throws std::invalid_argument for a format this Op does not support.
[[nodiscard]] RecordGeometry record_geometry(QType format);

/// The size of one expert: hidden size H and intermediate size I of a [E, H, I] bank. The Op's original
/// geometry is [2560, 640] (kHidden, kIntermediate, Qwen3.8-Flash-Next); moe_experts_narrow serves
/// kDsv4Shape and kQwen4A3bShape too.
struct MoeShape {
    std::int32_t hidden       = kHidden;
    std::int32_t intermediate = kIntermediate;
};
inline constexpr MoeShape kDsv4Shape{5120, 2304}; // DeepSeek-V4.1-Flash
// Qwen4-35B-A3B (qwen4exp): Qwen's record formats (IQ2_S, IQ2_XXS, IQ1_M, Q2_0, IQ2_XS, IQ3_XXS, IQ3_S or IQ4_XS
// gate/up; Q2_0 or IQ4_NL down) at hidden 2048 and intermediate 512. moe_experts_narrow serves it, and so does
// moe_experts for a call with x.ne[0] == 2048 (it hands the call over): the narrow kernels at every width, staged
// gate/up only, no CPU-served misses and no caller's A8 input.
inline constexpr MoeShape kQwen4A3bShape{2048, 512};

/// record_geometry for a bank of this shape. Unlike record_geometry(format), which keeps to the Qwen3.8 formats
/// (Q2_0 and IQ4_NL downs), this accepts every registered record format whose parts tile the shape (hidden a
/// multiple of the gate/up block, intermediate of the down block), the K-quant down pairs among them.
[[nodiscard]] RecordGeometry record_geometry(QType format, MoeShape shape);

enum class CpuIsa : std::uint8_t { kScalar, kAvx2 };

[[nodiscard]] const char* cpu_isa_name(CpuIsa isa);
[[nodiscard]] bool cpu_isa_supported(CpuIsa isa);
[[nodiscard]] CpuIsa best_cpu_isa();

// One expert on the calling thread: y[c][0..H) = Expert(x[c][0..H)) for c < ncols (1..8), BF16.
// Bit-identical to every GPU placement and to CpuExpertTeam.
void expert_forward_cpu(CpuIsa isa, QType format, const std::uint8_t* record, int ncols,
                        const std::uint16_t* const* x, std::uint16_t* const* y);
// The same for an expert of `shape` (hidden and intermediate multiples of 64; Qwen4-35B-A3B's kQwen4A3bShape).
void expert_forward_cpu(CpuIsa isa, QType format, MoeShape shape, const std::uint8_t* record, int ncols,
                        const std::uint16_t* const* x, std::uint16_t* const* y);

struct CpuExpertJob {
    const std::uint8_t* record = nullptr;
    QType format               = QType::BF16;
    MoeShape shape{};          // the expert's shape, at most the team's (Options::shape)
    int ncols                  = 0; // 1..kMaxColumns
    const std::uint16_t* x[kMaxColumns]{};
    std::uint16_t* y[kMaxColumns]{};
};

// The CPU expert engine's worker team: a round quantizes every job's columns, computes gate/up
// units of 32 intermediates with SwiGLU and the A8 cast of h, then the down row groups, each phase
// handed out through an atomic counter. Outputs equal expert_forward_cpu's bit for bit for every
// worker count. The calling thread is worker 0; idle workers spin, then park.
class CpuExpertTeam {
public:
    struct Options {
        int workers         = 1; // including the calling thread, 1..64
        CpuIsa isa          = best_cpu_isa();
        int max_jobs        = 16; // per round
        int spin_iterations = 1 << 16;
        // The largest expert shape a job may have (sizes the team's buffers).
        MoeShape shape{};
        // Optional liveness word: every worker atomically increments it as it takes each work item,
        // so it keeps changing for as long as a round makes progress (CpuMissService's heartbeat).
        std::uint32_t* progress = nullptr;
    };
    explicit CpuExpertTeam(Options options);
    ~CpuExpertTeam();
    CpuExpertTeam(const CpuExpertTeam&)            = delete;
    CpuExpertTeam& operator=(const CpuExpertTeam&) = delete;

    // Computes every job; returns when all outputs are written. Not reentrant.
    void run(std::span<const CpuExpertJob> jobs);
    [[nodiscard]] int workers() const;
    [[nodiscard]] CpuIsa isa() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace offloaded_moe

struct MoeRouting {
    Tensor ids;         // I32 [k, T]
    Tensor weights;     // FP32 [k, T]
    Tensor shared_gate; // FP32 [T]
};

/// logits: FP32 [E + 1, T], the router rows followed by the shared-expert gate row.
void moe_route(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, cudaStream_t stream);

/// Device-side dispatch of the routed (column, slot) entries by expert. Every array is
/// caller-owned device memory sized for `max_entries = k * T` entries and E experts.
struct MoeDispatch {
    std::int32_t* counts    = nullptr; // [E]
    std::int32_t* offsets   = nullptr; // [E + 1]
    std::int32_t* cursor    = nullptr; // [E] scratch
    std::int32_t* entries   = nullptr; // [k*T]: t * k + slot, grouped by expert
    std::int32_t* jobs      = nullptr; // [E]: experts with entries, ascending id
    std::int32_t* job_count = nullptr; // [1]
};

[[nodiscard]] std::size_t moe_dispatch_bytes(std::int32_t experts, std::int32_t entries);
[[nodiscard]] MoeDispatch carve_moe_dispatch(void* base, std::int32_t experts, std::int32_t entries);
/// Fills `dispatch` from routing.ids: counts, offsets (exclusive scan, offsets[E] = k*T), jobs in
/// ascending expert id, job_count, and entries grouped by expert (their order within an expert is
/// unspecified: atomics; moe_route_dispatch fixes it for decode-width calls). When `route_log` is
/// not null it also receives a copy of the k*T ids. An id outside [0, E) (moe_route writes one only
/// for a column it cannot rank, an all-NaN one) is logged but not dispatched, and offsets[E] counts
/// only the dispatched entries. The arrays need no clearing between calls, so a captured call replays correctly.
void moe_dispatch(const MoeRouting& routing, std::int32_t experts, MoeDispatch& dispatch,
                  std::int32_t* route_log, cudaStream_t stream);

/// The widest call moe_route_dispatch routes and dispatches in one launch (decode, MTP rounds).
inline constexpr std::int32_t kMoeRouteDispatchColumns = 16;

/// moe_route(logits, top_k, routing) then moe_dispatch(routing, E, dispatch, route_log) with
/// E = logits.ne[0] - 1, with the same requirements: the same routing bits (the same device code),
/// counts, offsets, jobs, job_count and route log. A call of at most kMoeRouteDispatchColumns
/// columns runs as one launch (one CTA) whose entries are in a fixed order: within each expert in
/// ascending entry index (t * k + slot), so every array equals offloaded_moe::plan_dispatch
/// (src/ops/offloaded_sparse_moe/dispatch_plan.h) of the routed ids. A wider call runs the two Ops,
/// whose order within an expert is unspecified. Consumers still must not depend on that order (both
/// routes feed them): moe_experts and moe_combine give the same bits for any order.
void moe_route_dispatch(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                        std::int32_t* route_log, cudaStream_t stream);

/// Same as moe_route_dispatch, and when route_dispatch_256_kernel is selected (E <= 256, T <= 16,
/// k * T <= 128) fuses the A8 precast of `x` (BF16 [H, T]) onto idle SMs in the same launch.
/// Returns true when `precast_codes` and `precast_scales` were filled by the fused launch.
bool moe_route_dispatch_precast(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                                std::int32_t* route_log, const Tensor& x, std::int8_t* precast_codes,
                                float* precast_scales, cudaStream_t stream);

/// CPU-served misses. When enabled for a call (max_jobs > 0 and the call has at most max_columns
/// columns), up to max_jobs of its non-resident experts with at most max_job_columns columns, the
/// fewest-column ones first, are published as a request in mapped host memory with the x columns
/// they read (compacted: the request's column k is x's k-th column read by a chosen job, in column
/// order) and computed by the host's expert engine while the GPU computes the other jobs. Of the
/// call's M misses, M / pcie_divisor stay on the GPU (0: the CPU takes up to max_jobs); with
/// share_den > 0 the share rule replaces the divisor: the CPU takes min(max_jobs,
/// (2 * share_num * M + share_den) / (2 * share_den)) of them (share_num / share_den of the misses,
/// halves rounded up; offloaded_moe::select_prefill_cpu_jobs states it on the host). The wait
/// lasts as long as the host's heartbeat word keeps changing; when it stops for
/// kHeartbeatTimeoutNs the call writes kErrorHostSilent to the source's error word and leaves its
/// CPU outputs unwritten (without an error word it traps). A call whose error word is already set
/// when it starts hands the host nothing: the GPU computes every job, and the call neither publishes
/// nor waits, so a host that stopped costs one timeout until the caller clears the word.
struct MoeCpuChannel {
    offloaded_moe::MissRequest* request = nullptr; // mapped host memory
    std::uint16_t* x                    = nullptr; // mapped BF16 [H, max_columns]
    const std::uint16_t* y              = nullptr; // mapped BF16 [H, max_jobs * kMaxColumns]
    const std::uint32_t* done           = nullptr; // mapped; the host writes the answered sequence
    const std::uint32_t* heartbeat      = nullptr; // mapped; changes while the host is alive
    std::uint32_t* sequence             = nullptr; // device block (kChannelDeviceBytes): the publish counter first
    std::int32_t layer                  = 0;
    std::int32_t max_jobs               = 0; // 0 disables
    std::int32_t max_columns            = 0;
    std::int32_t pcie_divisor           = 3;
    // 1..kMaxCpuSplitColumns; a job wider than kMaxColumns takes ceil(width / 8) request slots, and
    // max_jobs bounds the slots.
    std::int32_t max_job_columns        = offloaded_moe::kMaxColumns;
    // The share rule (prefill calls): 0 <= share_num <= share_den; share_den == 0 keeps the divisor.
    // Two 16-bit words in the struct's tail padding, so its size and every kernel's parameter
    // offsets are unchanged.
    std::int16_t share_num = 0;
    std::int16_t share_den = 0;
};

// The `done` block of a channel (64 bytes of mapped memory, zero at first): word 0 the answered sequence, word 2 the
// heartbeat. With word kLegSwitchWord nonzero, the wait of each call counts its leg on the device clock, from the
// plan's publish to the wait seeing the answer, into the three U64 at word kLegCountersWord: the sum, the calls, and
// the calls whose answer was there at the wait's first look (PeerMissService::set_timed, NINFER_DECODE_STAGES).
//
// The channel's device block (MoeCpuChannel::sequence: kChannelDeviceBytes of the primary's memory, zero at first):
// word 0 counts the published requests, word 1 is the device's copy of the leg switch. With it nonzero the plan and
// the wait add each call's figures to the U64 counters of LocalCounter (device atomics, no round trip over PCIe): the
// calls planned, the entries of their resident experts (the ones this GPU computes), how many resident experts each
// call had (kLocalExpertBuckets: 0, 1, 2, 3-4, 5-8, 9-12, 13-16, more) and how many columns each one had
// (kLocalColumnBuckets: 1, 2, 3, 4, 5-8, more); and for each call that published, the plan's time up to the publish,
// the time from the publish to the wait's first look at done (this GPU's own work after it: its experts, the shared
// expert), and the time from that look to the answer (0 when it was there: the wait on the peer).
namespace offloaded_moe {
inline constexpr std::size_t kLegSwitchWord   = 1;
inline constexpr std::size_t kLegCountersWord = 4;
inline constexpr std::size_t kChannelDeviceBytes = 256;
inline constexpr std::size_t kLocalExpertBuckets = 8, kLocalColumnBuckets = 6;
// U64 indices into the device block (index 0 holds words 0 and 1).
enum LocalCounter : std::size_t {
    kLocalCalls        = 1,
    kLocalEntries      = 2,
    kLocalExperts      = 3,                                  // kLocalExpertBuckets
    kLocalColumns      = kLocalExperts + kLocalExpertBuckets, // kLocalColumnBuckets
    kLocalPlanNs       = kLocalColumns + kLocalColumnBuckets,
    kLocalOwnNs        = kLocalPlanNs + 1,
    kLocalPublished    = kLocalOwnNs + 1,
    kLocalWaitNs       = kLocalPublished + 1,
    kLocalCounterCount = kLocalWaitNs + 1
};
static_assert(kLocalCounterCount * 8 <= kChannelDeviceBytes, "the channel's device block holds its counters");
} // namespace offloaded_moe

/// The narrow route's gate/up kernel (MoeExpertSource::gate_up_variant). Both compute the canonical
/// rowdot of every gate and up row, so the outputs are the same bits.
///   Staged:    a CTA per (16 intermediates, job) copies its weight slice to shared memory with
///              cp.async and computes it there (the default).
///   Registers: a co-resident grid loops over (8 intermediates, job) items; a warp loads one gate
///              and one up row straight into registers, and the third pass of their 80 sub-blocks
///              runs the gate row on lanes 0-15 and the up row on lanes 16-31. Reads the precast
///              input, so it requires MoeExpertSource::precast_input.
enum class GateUpVariant : std::uint8_t { Staged, Registers };

struct MoeExpertSource {
    QType format                     = QType::BF16; // the layer's record format
    // Cast x to A8 once per call into the workspace (codes [T][2560], then FP32 scales [T][80]: the
    // canonical cast), which the narrow route's gate/up CTAs read instead of each casting their
    // columns again. The same codes, so the same outputs bit for bit. The call's workspace grows by
    // the two planes (moe_experts_workspace_bytes with precast_input). Declared beside `format` so
    // it lies in that field's padding and the struct's layout is unchanged.
    bool precast_input               = false;
    // The narrow route's gate/up kernel (GateUpVariant); Registers requires precast_input. Also in
    // `format`'s padding.
    GateUpVariant gate_up_variant    = GateUpVariant::Staged;
    // Partial RAM residency (NInfer-3090, --partial-ram-residency): host_records is a device table of
    // E device-readable host addresses (const std::uint8_t* const*, set_host_slots), expert e's
    // record at entry e, instead of a bank of records record_stride apart. An entry is read only
    // for an expert whose frames[e] is -1 (it may be null otherwise); each address is 16-byte
    // aligned. Requires staging_slots > 0: the stage pass resolves every record, so the expert
    // kernels never read the table. Also in `format`'s padding.
    bool host_slots                  = false;
    const std::uint8_t* frame_base   = nullptr;
    const std::int32_t* frames       = nullptr; // device [E]: frame of a resident expert, else -1
    const std::uint8_t* host_records = nullptr; // pinned host bank, device-readable (mapped)
    std::uint64_t record_stride      = 0;       // >= record bytes, a multiple of 16
    // Device frames are frame_stride apart (0: record_stride), so one frame pool can hold the
    // records of layers whose formats differ in size; >= record_stride and a multiple of 16.
    std::uint64_t frame_stride       = 0;
    // Optional mapped word: a call whose host stopped answering writes layer << 16 | code there;
    // that call's outputs are undefined and the caller must fail the round. The caller clears it.
    std::uint32_t* error        = nullptr;
    std::uint8_t* staging_base  = nullptr; // device slots, record_stride apart
    std::int32_t staging_slots  = 0;       // 0: misses are read zero-copy
    // A staging pass with at most this many misses reads them zero-copy instead of copying them to
    // slots first: the expert kernels' CTAs of a miss then fetch its slices over PCIe while the
    // resident jobs' CTAs compute. Applies to single-column (T == 1) calls only: it was measured
    // for decode, and a wider call stages its misses whatever this is. 0: every miss of a staged
    // call is staged.
    std::int32_t zero_copy_misses = 0;
    MoeCpuChannel cpu;
};

/// Points `source` at a per-expert host address table (MoeExpertSource::host_slots): device memory
/// [E] of mapped host addresses.
inline void set_host_slots(MoeExpertSource& source, const std::uint8_t* const* table) noexcept {
    source.host_slots   = true;
    source.host_records = reinterpret_cast<const std::uint8_t*>(table);
}

/// Workspace of one moe_experts call of `columns` (T) columns and `entries` (k*T) routed entries.
/// With `precast_input` (MoeExpertSource::precast_input) it holds the call's A8 input too: T * 2560
/// code bytes and T * 320 scale bytes more, each rounded up to 256 bytes.
[[nodiscard]] std::size_t moe_experts_workspace_bytes(std::int32_t max_jobs, std::int32_t entries,
                                                      std::int32_t columns, bool precast_input = false);

/// x: BF16 [H, T]. outputs: BF16 [H, k*T], column t*k + slot receives expert ids[slot, t]'s
/// output for column t. max_jobs bounds the job count the grid covers (min(E, k*T)).
///
/// H is 2560 ([E, 2560, 640] records, everything below) or 2048: a call with x.ne[0] == 2048 is
/// moe_experts_narrow at offloaded_moe::kQwen4A3bShape (the narrow kernels at every width; no wide route, CPU
/// channel, register variant or `input`, each refused), and moe_experts_workspace_bytes covers it.
///
/// Non-resident records are first copied to `staging_slots` device slots by a few CTAs that keep
/// their reads within a compact address window, then read from there; the jobs run in passes of
/// staging_slots jobs. staging_slots == 0 reads misses zero-copy, and so does a single-column
/// (T == 1) pass with at most source.zero_copy_misses misses (decided on the device, so a captured
/// call follows each replay's routing).
///
/// Routes: an expert with at most offloaded_moe::kMaxColumns columns in the call takes the narrow
/// route (dp4a rowdots); one with more takes the wide route (integer tensor-core GEMM tiles of 64
/// columns, the sub-blocks visited in the order of the canonical butterfly's leaves); in a call of
/// 512 columns or more every expert takes the wide route. Both produce the canonical bits, so the
/// route is invisible in the outputs. A call of more than kMaxColumns
/// columns needs the larger workspace moe_experts_workspace_bytes returns for it.
///
/// With source.precast_input one kernel casts every column of x to A8 before the passes (skipped
/// in a call where every expert takes the wide route, which casts x itself) and the narrow gate/up
/// kernels copy a column's codes and scales instead of casting it in every CTA. With
/// source.gate_up_variant == GateUpVariant::Registers (which requires precast_input or an `input`
/// cast; refused otherwise) the narrow gate/up rows are computed from registers by a co-resident grid instead,
/// reading the precast codes in place; the down kernel is the same.
///
/// With wait_for_cpu == false the call returns before placing CPU-served outputs; the caller may
/// enqueue unrelated work (the shared expert) and must call moe_experts_cpu_wait with the same
/// arguments before reading `outputs`. The workspace stays reserved until then.
///
/// `input`, when its planes are set, is x's A8 cast already made by the caller (hc_fused_read
/// writes it beside x): codes [T][2560] and FP32 scales [T][80], 16-byte aligned, the canonical
/// cast's bits (those the precast kernel writes). The call then runs as with source.precast_input,
/// reading these planes instead of casting x (no cast kernel), and the workspace needs no planes of
/// its own (moe_experts_workspace_bytes with precast_input false suffices). The same outputs.
struct MoeA8Input {
    const std::int8_t* codes = nullptr;
    const float* scales      = nullptr;
};
void moe_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                 std::int32_t top_k, std::int32_t max_jobs, void* workspace, Tensor& outputs,
                 cudaStream_t stream, bool wait_for_cpu = true, MoeA8Input input = {});

/// The narrow route (dp4a rowdots, the staged gate/up kernel) for experts of another shape than
/// [2560, 640]: DeepSeek-V4.1-Flash's kDsv4Shape [5120, 2304], whose records pair IQ1_M, IQ2_XXS and IQ2_XS blocks
/// (ggml_rec_iq1_m_iq1_m ... ggml_rec_iq2_xs_iq2_xs) and whose SwiGLU is clamped to [-10, 10] (up) and
/// below 10 (gate), as in training. Same contract as moe_experts (the staged/zero-copy placement of misses, the
/// precast input, the canonical A8 arithmetic: the outputs are the bits the host decoder would give), without what
/// DeepSeek-V4 does not use yet: CPU-served misses, the wide (prefill) route, the register gate/up variant and a
/// caller-supplied A8 input; each is refused. Any number of columns is served (an expert with more than 8 takes
/// several passes over its weights), only slowly past 8. `outputs` are BF16 [H, k*T] per expert entry, unweighted: the
/// routing weight and the shared expert are the caller's (moe_combine does not fit DeepSeek-V4's mixing).
/// Throws std::invalid_argument for a shape or record format it does not serve.
[[nodiscard]] std::size_t moe_experts_narrow_workspace_bytes(offloaded_moe::MoeShape shape, std::int32_t max_jobs,
                                                             std::int32_t entries, std::int32_t columns,
                                                             bool precast_input = false);
//
// Qwen4-35B-A3B's kQwen4A3bShape also takes CPU-served misses (MoeExpertSource::cpu, a CpuMissService of that shape),
// as moe_experts does at [2560, 640]: with wait_for_cpu == false the caller places them with moe_experts_cpu_wait.
// `job_columns`, when positive, is the most columns a job of the call has: the narrow kernels' column template (1, 4
// or 8 columns a pass) follows it instead of x's column count, which is larger when x holds every job's columns apart
// (the peer library's calls). The template bounds a pass, never the result: the same bits either way.
// `gate_up_done`, when not null, is recorded on `stream` between each pass's gate/up and down kernels (profiles: the
// peer library's NINFER_PEER_NARROW_PROFILE; a call of one pass records it once).
void moe_experts_narrow(offloaded_moe::MoeShape shape, const Tensor& x, const MoeDispatch& dispatch,
                        const MoeExpertSource& source, std::int32_t top_k, std::int32_t max_jobs, void* workspace,
                        Tensor& outputs, cudaStream_t stream, bool wait_for_cpu = true, MoeA8Input input = {},
                        std::int32_t job_columns = 0, cudaEvent_t gate_up_done = nullptr);

/// Waits for the host's answer to a moe_experts call made with wait_for_cpu == false and places
/// its outputs; a no-op when that call published no request.
void moe_experts_cpu_wait(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                          std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream);

/// y = bf16(sum_slot w * outputs + shared_gate * shared), BF16 [H, T]; FP32 fma chain in slot
/// order, then the shared term. H is limited to 65535 * 256 (one grid-y tile per 256 values) and
/// top_k * T to INT_MAX; larger extents are refused before launch.
void moe_combine(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared, Tensor& y,
                 cudaStream_t stream);

/// moe_combine, then hyper_connection_inject(y, inject, residual) in the same launch: inject FP32
/// [S, T], residual BF16 [S*H, T] (S <= 64). The same y and residual bits as the two calls.
void moe_combine_inject(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared, Tensor& y,
                        const Tensor& inject, Tensor& residual, cudaStream_t stream);

/// A wide call's routed experts split between this GPU and a peer GPU (NINFER_PEER_PREFILL,
/// offloaded_moe::PeerMissService::wide_submit). The experts whose entry in the call's frame table is -1 are the
/// peer's: it computes, for every column that routes to one of them, the routing-weighted sum of those experts'
/// outputs, from its own memory, while this GPU computes its resident experts. Device arrays of
/// moe_peer_split_bytes(top_k, T), carved by carve_moe_peer_split.
struct MoePeerSplit {
    std::int32_t* count   = nullptr; // [1]: n, the columns that route to a peer expert
    std::int32_t* columns = nullptr; // [T]: their columns of the call, ascending (the first n)
    std::int32_t* ids     = nullptr; // [k, T]: packed column j's experts per slot, -1 for a slot of this GPU
    float* weights        = nullptr; // [k, T]: packed column j's routing weights, as routed
};
[[nodiscard]] std::size_t moe_peer_split_bytes(std::int32_t top_k, std::int32_t columns);
[[nodiscard]] MoePeerSplit carve_moe_peer_split(void* base, std::int32_t top_k, std::int32_t columns);

/// After moe_route and before moe_dispatch: `frames` (device I32 [experts], the call's frame table) marks the peer's
/// experts (-1). Fills `split` (the packed columns in ascending order, one deterministic pass) and
/// exchange[:, j] = x[:, columns[j]] for j < n (BF16 [H, T]; the peer's input), and rewrites `routing` for this GPU:
/// a peer slot's id becomes -1, so moe_dispatch leaves it out, and its weight 0, except each packed column's first
/// peer slot, whose weight becomes 1: moe_peer_place puts the peer's sum in that slot's output. An id outside
/// [0, experts) (a column moe_route could not rank) is left as it is. Every T >= 1; H a multiple of 8, x and
/// exchange 16-byte aligned.
///
/// `resident_percent` (0 to 100; NINFER_PEER_PREFILL_RESIDENT) hands the peer that share of the call's resident
/// work too: whole resident experts, the most pairs (routed entries) of this call first, ties to the lower id, while
/// the pairs handed so far are below that percent of the resident pairs, rounded up; at 100 every resident expert the
/// call routes to. They are then the peer's like the non-resident ones. 0 hands none: the split above, unchanged.
void moe_peer_split(const Tensor& x, MoeRouting& routing, const std::int32_t* frames, std::int32_t experts,
                    const MoePeerSplit& split, Tensor& exchange, cudaStream_t stream, std::int32_t resident_percent = 0);

/// Once the peer's sums are in exchange[:, j] (BF16 [H, n]): for each packed column j, the output of its first peer
/// slot (outputs column columns[j] * k + slot, BF16 [H, k * T]) becomes exchange[:, j] and those of its other peer
/// slots zero; the outputs of this GPU's slots are untouched. moe_combine (or moe_combine_inject) over the rewritten
/// routing then gives bf16(sum over this GPU's slots of w * output, plus the peer's sum, plus the shared term): the
/// peer's experts arrive pre-summed and rounded to BF16 once, so the result is not bitwise the all-local call's.
void moe_peer_place(const MoePeerSplit& split, const Tensor& exchange, std::int32_t top_k, Tensor& outputs,
                    cudaStream_t stream);

namespace offloaded_moe {

// What answers the requests moe_experts publishes for the experts the GPU hands off: the mapped request of each of
// its MoeCpuChannels is served with the experts' BF16 outputs and the request's sequence. Contract: the outputs equal
// the GPU's bit for bit, and the service outlives every call that uses its channels; its destructor runs only when no
// call is pending.
class MissService {
public:
    MissService()                              = default;
    virtual ~MissService()                     = default;
    MissService(const MissService&)            = delete;
    MissService& operator=(const MissService&) = delete;

    // Layer `layer`'s channel. Channels of one service share its buffers, so their calls must not overlap.
    [[nodiscard]] virtual MoeCpuChannel channel(int layer) const = 0;
    [[nodiscard]] virtual std::uint64_t served_requests() const noexcept = 0;
    [[nodiscard]] virtual std::uint64_t served_experts() const noexcept  = 0;
    // Why the service stopped serving; empty while it serves.
    [[nodiscard]] virtual std::string failure() const = 0;
};

// The host side of CPU-served misses: a service thread watches the mapped request that moe_experts
// publishes, computes the requested experts with a CpuExpertTeam (the service thread is worker 0)
// from the layers' pinned banks, writes the BF16 outputs to mapped memory and answers with the
// request's sequence. Its outputs equal the GPU's bit for bit.
//
// The service owns its mapped channel buffers and one 4-byte device counter, allocated at
// construction. It must outlive every call that uses its channels, and its destructor must run only
// when no call is pending.
class CpuMissService : public MissService {
public:
    struct Layer {
        const std::uint8_t* records = nullptr; // pinned host bank, record_stride apart
        std::uint64_t record_stride = 0;
        QType format                = QType::BF16;
        // Partial RAM residency: host [E] addresses of each expert's record (null for one in VRAM,
        // which the GPU never hands the CPU), read in place of `records`; owned by the caller, who
        // changes entries only while no call is pending, each with a release store through
        // std::atomic_ref (the service loads them with acquire). Null: the bank.
        const std::uint8_t* const* slots = nullptr;
    };
    struct Options {
        int workers         = 6;  // including the service thread
        int max_jobs        = 4;  // CPU-served experts per layer call, at most kMaxCpuJobs
        int max_columns     = 64; // calls with more columns stay on the GPU, at most kMaxCpuCallColumns
        int pcie_divisor    = 3;  // misses / pcie_divisor stay on the GPU (0: none)
        int max_job_columns = kMaxColumns;
        CpuIsa isa          = best_cpu_isa();
        // Every layer's expert shape ([2560, 640]; Qwen4-35B-A3B: kQwen4A3bShape).
        MoeShape shape{};
    };

    CpuMissService(std::vector<Layer> layers, Options options);
    ~CpuMissService() override;
    CpuMissService(const CpuMissService&)            = delete;
    CpuMissService& operator=(const CpuMissService&) = delete;

    // Layer `layer`'s channel with the service's options. A caller may narrow its max_jobs and
    // max_columns (never above the options, which size the buffers) and choose its rule
    // (pcie_divisor, or share_num / share_den); channels of one service share its buffers, so their
    // calls must not overlap (calls in stream order, each wait before the next call's plan).
    [[nodiscard]] MoeCpuChannel channel(int layer) const override;
    [[nodiscard]] std::uint64_t served_requests() const noexcept override;
    [[nodiscard]] std::uint64_t served_experts() const noexcept override;
    // The experts every service of this process has computed since it started (tests and
    // diagnostics that cannot reach the service itself).
    [[nodiscard]] static std::uint64_t process_served_experts() noexcept;
    // Why the service thread stopped serving; empty while it serves.
    [[nodiscard]] std::string failure() const override;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// The misses on a second GPU: the same mapped channel as CpuMissService, answered by the peer library
// (include/ninfer/ops/peer_experts_abi.h; libninfer_peer_experts.so of the peer's architecture, opened with dlopen),
// which keeps the experts' records in the peer's memory and computes them there. Its outputs equal the GPU's and the
// CPU service's bit for bit.
//
// A service thread watches the request as the CPU service's does and calls the library; a second thread keeps the
// heartbeat changing while a call is inside the library, for at most kPeerCallLimitNs, so a long call (a first one
// copies every record it asks for) is not mistaken for a silent host and a library that never returns still ends
// the device's wait. A call the library refuses stops the service: it never answers again and failure() says why.
//
// The service owns its mapped channel buffers and one 4-byte counter on the device that is current at construction
// (the primary). It must outlive every call that uses its channels, and its destructor must run only when no call
// is pending.
inline constexpr std::uint64_t kPeerCallLimitNs = 30000000000ULL;

class PeerMissService : public MissService {
public:
    using Layer = CpuMissService::Layer;
    struct Options {
        // The peer among the process's CUDA devices: its ordinal, its GPU UUID (as nvidia-smi prints it, with or
        // without "GPU-"), or a part of its name ("V100", "RTX 4090"), which must name one device only. Never the
        // device that is current at construction.
        std::string device;
        std::string library;           // libninfer_peer_experts.so built for the peer's architecture
        std::uint64_t vram_bytes = 0;  // the peer's expert cache; 0: its free memory less 1,024 MiB
        int max_jobs    = kMaxCpuJobs; // jobs of one layer call, at most kMaxCpuJobs
        int max_columns = 64;          // calls with more columns stay on the primary, at most kMaxCpuCallColumns
        int experts     = 0;           // experts of every layer
        // Every layer's expert shape ([2560, 640]; Qwen4-35B-A3B: kQwen4A3bShape).
        MoeShape shape{};
        // The wide entry (wide_submit): layer calls of up to wide_columns columns (0: no wide entry), which the peer
        // computes wide_piece columns at a time with top_k routed experts a column. Its pinned buffers (a call's
        // packed x, routing and sums) are allocated at construction, and the default budget leaves the library's
        // wide buffers (peer/peer_wide.h) free beside the 1,024 MiB.
        int wide_columns = 0;
        int wide_piece   = 4096;
        int top_k        = 8;
        // Wide calls in flight at once, 1 or 2: with 2 a caller may submit a call before joining the one before it
        // (NINFER_PEER_PREFILL_INTERLEAVE's halves). Each call in flight has its own pinned sums.
        int wide_depth = 1;
        // Whether a wide call hands the peer its whole routing first, so the peer loads the call's records on a
        // stream of their own ahead of the pieces (ABI version 5); false: each piece's records once the piece is
        // ready, on the peer's compute stream (NINFER_PEER_PREFILL_ROUTED=0, to compare).
        bool wide_routed = true;
    };

    PeerMissService(std::vector<Layer> layers, Options options);
    ~PeerMissService() override;
    PeerMissService(const PeerMissService&)            = delete;
    PeerMissService& operator=(const PeerMissService&) = delete;

    // Layer `layer`'s channel: every miss of at most kMaxColumns columns may go (pcie_divisor 0). A caller may
    // narrow its max_jobs and max_columns (never above the options, which size the buffers), widen its
    // max_job_columns and choose its rule, as with CpuMissService::channel.
    [[nodiscard]] MoeCpuChannel channel(int layer) const override;
    [[nodiscard]] std::uint64_t served_requests() const noexcept override;
    [[nodiscard]] std::uint64_t served_experts() const noexcept override;
    // The experts every peer service of this process has computed since it started (tests and diagnostics that
    // cannot reach the service itself).
    [[nodiscard]] static std::uint64_t process_served_experts() noexcept;
    [[nodiscard]] std::string failure() const override;
    // What the narrow calls (verification and decode rounds) did since the service started (a caller takes
    // differences): the layer calls answered, the experts they named (a job split over several request slots is one
    // expert; served_experts counts the slots), the records the peer had to load for them, of those the ones that
    // displaced another, and the time the service thread spent inside the library. With set_timed: of that time,
    // host_ns up to the library's last enqueue and device_ns the peer's stream (ninfer_peer_narrow_timing); and the
    // calls' legs on the primary's clock (kLegCountersWord): their sum, count, and the calls whose answer was in place
    // when the primary's wait looked first.
    // And with set_timed, the calls' shapes: how many calls named 1, 2, 3-4, 5-8, 9-12, 13-16, 17-32 and more experts
    // (expert_bucket), how many of their experts had 1, 2, 3, 4, 5-8 and more columns (column_bucket), and their entries
    // and x columns summed.
    static constexpr std::size_t kExpertBuckets = 8, kColumnBuckets = 6;
    static constexpr std::array<const char*, kExpertBuckets> kExpertBucketNames = {"1", "2", "3-4", "5-8", "9-12",
                                                                                     "13-16", "17-32", "33+"};
    static constexpr std::array<const char*, kColumnBuckets> kColumnBucketNames = {"1", "2", "3", "4", "5-8", "9+"};
    [[nodiscard]] static constexpr std::size_t expert_bucket(std::uint64_t n) noexcept {
        return n <= 2 ? (n == 0 ? 0 : n - 1) : n <= 4 ? 2 : n <= 8 ? 3 : n <= 12 ? 4 : n <= 16 ? 5 : n <= 32 ? 6 : 7;
    }
    [[nodiscard]] static constexpr std::size_t column_bucket(std::int32_t n) noexcept {
        return n <= 4 ? static_cast<std::size_t>(n < 1 ? 0 : n - 1) : n <= 8 ? 4 : 5;
    }
    struct NarrowStats {
        std::uint64_t requests = 0, experts = 0, loaded = 0, evicted = 0, busy_ns = 0;
        std::uint64_t host_ns = 0, device_ns = 0, leg_ns = 0, legs = 0, ready_legs = 0;
        std::array<std::uint64_t, kExpertBuckets> experts_per_call{};
        std::array<std::uint64_t, kColumnBuckets> columns_per_expert{};
        std::uint64_t entries = 0, columns = 0;
        // With set_timed, the primary's side of the same layer calls (the channel's LocalCounter): the calls planned,
        // their resident experts' entries, resident experts a call (kLocalExpertBucketNames) and columns a resident
        // expert (kColumnBucketNames); and over the calls that published, the plan's time up to the publish, this
        // GPU's own work from the publish to its wait's first look, and the wait from that look to the answer.
        std::uint64_t local_calls = 0, local_entries = 0;
        std::array<std::uint64_t, kLocalExpertBuckets> local_experts_per_call{};
        std::array<std::uint64_t, kLocalColumnBuckets> local_columns_per_expert{};
        std::uint64_t plan_ns = 0, own_ns = 0, published = 0, wait_ns = 0;
        // With set_timed and NINFER_PEER_NARROW_PROFILE=1: the calls the library profiled and its stream's stages
        // (ninfer_peer_narrow_profile: before, input across the link, gate/up, down, scatter across the link), summed.
        std::uint64_t profile_calls = 0;
        std::array<std::uint64_t, 5> profile_ns{};
    };
    static constexpr std::array<const char*, kLocalExpertBuckets> kLocalExpertBucketNames = {
        "0", "1", "2", "3-4", "5-8", "9-12", "13-16", "17+"};
    static_assert(kLocalColumnBuckets == kColumnBuckets, "a resident expert's columns take the peer's buckets");
    [[nodiscard]] NarrowStats narrow_stats() const noexcept;
    // NINFER_DECODE_STAGES: times the narrow calls from now on (on) or stops (off): the library's split, and the
    // waits' leg counters in the channels' done block (kLegSwitchWord).
    void set_timed(bool on);
    // NINFER_PEER_EVICT_HELD: the primary's residency (ninfer_peer_primary; host I32, expert e of layer l held when
    // table[l * stride + e] >= 0), which the peer's cache evicts first; null clears it. The caller keeps it alive.
    void set_primary_table(const std::int32_t* table, int stride);

    // The peer as CUDA names it, and the budget its cache was opened with.
    [[nodiscard]] const std::string& device_name() const noexcept;
    [[nodiscard]] std::uint64_t vram_bytes() const noexcept;

    // The wide entry (NINFER_PEER_PREFILL): one layer of a wide prefill call whose experts the primary does not hold,
    // computed by the peer beside the primary's own (ops::moe_peer_split, then moe_peer_place).
    //
    // wide_submit hands the service the layer and returns at once. Once `stream`'s work so far is done (the layer's
    // moe_peer_split), a service thread reads the packed column count, copies the packed x, ids and weights to pinned
    // memory in pieces of Options::wide_piece columns, has the library compute them (ninfer_peer_compute_wide, each
    // piece as soon as its copy is done) and copies each piece's sums back into `exchange` as the library writes
    // them; no piece's sums are written over columns of `exchange` still being read. `candidates` are the layer's
    // experts the primary does not hold (whose records the library may need to load: their RAM copies).
    //
    // wide_join blocks the calling thread until the peer is done, then makes `stream` wait for the sums' copies: no
    // kernel of the primary ever waits for the host or the peer, so nothing the primary's thread does while the peer
    // works (a launch, a module load) can wait on the peer. It throws when the call failed, or did not end within
    // kPeerCallLimitNs; the service has then failed (failure() says why). Up to Options::wide_depth calls in flight:
    // the service computes them in the order they were submitted, and each wide_join takes the oldest one not joined.
    // wide_abandon, when the caller gives its layers up (an exception), gives up every call in flight: the service
    // copies nothing more into their exchanges, and a later wide_submit waits for the one it would reuse to end.
    //
    // A candidate with no RAM copy (Layer::slots null: held in the primary's VRAM alone, which a resident expert
    // handed with moe_peer_split's resident_percent may be) is fetched from the primary when the peer must load it:
    // its frame in `frames`, frame_base + frame * frame_stride, copied to the library's staging buffer.
    struct WideCall {
        int layer = 0;
        int top_k = 0;                            // 1..Options::top_k
        MoePeerSplit split;                       // device, filled by moe_peer_split on `stream`
        Tensor exchange;                          // BF16 [hidden, T], T <= Options::wide_columns
        std::span<const std::int32_t> candidates; // copied by wide_submit
        std::span<const std::int32_t> frames;     // host [experts]: the call's frame table (copied), or empty
        const std::uint8_t* frame_base = nullptr; // the primary's frame pool
        std::uint64_t frame_stride     = 0;
    };
    void wide_submit(const WideCall& call, cudaStream_t stream);
    void wide_join(cudaStream_t stream);
    void wide_abandon() noexcept;
    [[nodiscard]] bool wide_enabled() const noexcept;
    // What the wide entry did, since the service started (a caller takes differences):
    //   calls, columns, pairs: layer calls handed over, their packed columns and routed entries (expert, column) the
    //     peer computed, of them resident_pairs on experts the call's table held on the primary (the resident share);
    //   fetched: records copied from the primary's VRAM to the peer (WideCall::frames);
    //   bytes_out / bytes_back: what crossed each card's link each way (x and routing out, the sums back);
    //   join_wait_ns: the time wide_join blocked its caller;
    //   primary_idle_ns: of the primary's stream, the time between the end of the work enqueued before wide_join and
    //     the sums' arrival, from two timing events on the stream (no synchronization: each pair is read two layer
    //     calls later, or by wide_stats);
    //   split_wait_ns: from when the service can start a call (its wide_submit, or the end of the call before it when
    //     it was submitted earlier) until the primary's split of the layer is done (the service thread waits for the
    //     primary's work before the layer's MoE: not the peer's time);
    //   busy_ns: from the split's end to the sums in host memory: the peer leg (copies out, the peer's stages, the
    //     last piece's copy back enqueued); idle_ns: from one call's sums to the next call's submit when that comes
    //     later, not counted across wide_mark;
    //   out_ns, back_ns: the primary's copies of the packed columns out and of the sums back, on its own clock (timing
    //     events around each piece's copies on the service's streams);
    //   upload_ns ... span_ns: the peer's stages on its clock (NinferPeerWideTimes; load_ns the time its experts
    //     waited for their records, which the library copies on a stream of their own ahead of the pieces);
    //   loaded, evicted: the records copied into the peer's cache, and of them those that displaced another.
    struct WideStats {
        std::uint64_t calls = 0, columns = 0, pairs = 0, resident_pairs = 0, fetched = 0, loaded = 0, evicted = 0;
        std::uint64_t bytes_out = 0, bytes_back = 0;
        std::uint64_t join_wait_ns = 0, primary_idle_ns = 0, split_wait_ns = 0, busy_ns = 0, idle_ns = 0;
        std::uint64_t out_ns = 0, back_ns = 0;
        std::uint64_t upload_ns = 0, load_ns = 0, dispatch_ns = 0, experts_ns = 0, combine_ns = 0, download_ns = 0,
                      span_ns = 0;
    };
    // Reads the timing events still pending (it waits for them: call it once their stream has finished).
    [[nodiscard]] WideStats wide_stats();
    // A prompt starts: the time since the last call's sums is not the peer's idle time.
    void wide_mark() noexcept;
    // Packed columns the wide entry has handed the peer, by this service and by every one of the process.
    [[nodiscard]] std::uint64_t served_wide_columns() const noexcept;
    [[nodiscard]] static std::uint64_t process_wide_columns() noexcept;
    // The most packed columns one wide layer call of this process handed the peer (tests: the calls were wide).
    [[nodiscard]] static std::int32_t process_widest_wide_call() noexcept;
    // The pairs on resident experts (the resident share) the wide entries of this process have handed the peer.
    [[nodiscard]] static std::uint64_t process_resident_pairs() noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace offloaded_moe

} // namespace ninfer::ops
