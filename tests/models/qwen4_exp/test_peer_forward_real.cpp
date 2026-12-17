// The misses on a second GPU through the public Engine (FlashNextOptions::peer_device, the server's --peer-device):
// Qwen4-35B-A3B on device 0 with a 4 GiB expert cache and partial RAM residency, so that about four experts in five
// are misses, and the peer library of the other architecture on device 1 (NINFER_TEST_PEER_LIBRARY, which the
// component's `prove` action sets to the other build's libninfer_peer_experts.so).
//
//   verification  MTP 3: 32 greedy tokens with the CPU miss service (--cpu-verify-misses) and with the peer, then
//                 with the peer and the decode clock (NINFER_DECODE_STAGES=1, with the peer library's stage split
//                 NINFER_PEER_NARROW_PROFILE=1 from then on), then with the peer library's narrow
//                 switches as well (NINFER_PEER_NARROW_FIT with NINFER_PEER_GATHER_ONCE, then with
//                 NINFER_PEER_FUSED_INPUT, then with NINFER_PEER_ARMED too). The ids, the MTP rounds,
//                 drafts and acceptances, and every round's logits are the same, bit for bit.
//   decode        no drafts: 32 greedy tokens on the primary alone (the misses read over PCIe) and with the peer
//                 under NINFER_PEER_DECODE=1, one request at a time: the same ids and the same logits, bit for bit.
//                 Then two requests at once (rounds of two rows): each one's ids are those of the request alone.
//
// The logits are compared through Program::probe_round_logits (a digest of every round's BF16 logits). In each case
// the peer must have served at least one expert.
//
// Without NINFER_TEST_QWEN4EXP_ARTIFACT the two cases cannot run: the test then checks what needs no model (the
// service refuses a peer that is the primary, a device that does not exist and a library that cannot be opened) and
// ends as skipped (77), so a run without the model shows it as not run. With the artifact a missing
// NINFER_TEST_PEER_LIBRARY, or a single GPU, is a failure.
//
// With --prefill (ctest's ninfer_peer_qwen4_prefill_test, whose environment lends wide prompt calls their frames and
// an expert stream as the two-card serve.sh does, in calls of 8,192 columns, the peer's pieces 1,536 wide) it runs
// the prefill case instead: a 9,000-token prompt without NINFER_PEER_PREFILL=1 and with it at
// NINFER_PEER_PREFILL_RESIDENT 0, 50 and 100, all with the peer:
//   prefill       its wide calls (at least one of 4,096 columns or more, none a multiple of the piece) hand the peer
//                 their non-resident experts, and resident pairs at a resident share only; without the flag it is
//                 handed none. Each flagged run's prompt's last logits stay within 40 * 2^-8 (normwise, relative)
//                 of the run without the flag: the
//                 peer's experts differ from the primary's within the per-layer criterion of ninfer_peer_prefill_test
//                 (2^-8 of a layer's MoE output beside the A8 gap, which both routes share), compounded at most
//                 linearly over the 40 layers; a lost or misplaced sum moves them by far more.
//   halves        then NINFER_PEER_PREFILL_INTERLEAVE at resident shares 0 and 50: every wide call runs in halves,
//                 interleaved (1) and in sequence (2). The prompt's logits, every decode round's logits and the ids
//                 are the same bit for bit either way (the overlap changes when work runs, never what it computes),
//                 and within 40 * 2^-8 of the run without the flag.
//   int8 route    then NINFER_SM89_WIDE_TC off and on, with the peer's prefill in interleaved halves and without it:
//                 the sm_89 card's wide Q8_0 experts on the int8 tensor-core route give the prompt's logits, every
//                 decode round's logits and the ids of the narrow route, bit for bit.

#include "models/qwen4_exp/execution/forward.h"
#include "models/qwen4_exp/program/expert_residency.h"
#include "models/qwen4_exp/program/program.h"
#include "ninfer/engine.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
namespace om = ninfer::ops::offloaded_moe;
using ninfer::models::qwen4_exp::ExpertResidency;
using ninfer::models::qwen4_exp::Program;
using ninfer::models::qwen4_exp::execution::Forward;

namespace {

constexpr std::uint32_t kTokens  = 32;
constexpr std::uint32_t kContext = 8192;
constexpr std::uint64_t kCache   = 4096ULL << 20;
constexpr const char* kPeer      = "1"; // the second CUDA device of the test's two

bool g_ok = true;

void expect(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { g_ok = false; }
}

// A fixed pseudo-random sequence of ordinary token ids (test_lanes_real.cpp).
std::vector<TokenId> synthetic(std::size_t length, std::uint32_t seed) {
    std::vector<TokenId> out;
    std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
    for (std::size_t i = 0; i < length; ++i) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        out.push_back(static_cast<TokenId>(2'000 + (state >> 40) % 9'000));
    }
    return out;
}

EngineOptions base_options(const std::string& artifact, std::uint32_t lanes, std::uint32_t mtp) {
    EngineOptions options;
    options.artifact_path                         = artifact;
    options.max_context                           = kContext;
    options.kv_capacity                           = KvCapacityPolicy::explicit_capacity(kContext);
    options.max_concurrency                       = lanes;
    options.prefill_chunk                         = 1024;
    options.kv_cache                              = KvCacheStorage::Int8Group64;
    options.context_cache.enabled                 = false;
    options.context_cache.host_capacity_bytes     = std::optional<std::size_t>(0);
    options.pending_timeout_ms                    = 3'600'000;
    options.flash_next.save_expert_state          = false;
    options.flash_next.allow_unlocked_host_memory = true;
    options.flash_next.partial_ram_residency      = true;
    options.flash_next.expert_cache_bytes         = kCache;
    if (mtp > 0) {
        options.speculative.backend      = SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = mtp;
    }
    return options;
}

void with_peer(EngineOptions& options, const std::string& library) {
    options.flash_next.peer_device  = kPeer;
    options.flash_next.peer_library = library;
}

class QuietSink final : public OutputSink {
public:
    void start(GenerationStart) override {}
    void progress(PromptProgress) override {}
    void publish(OutputDelta) override {}
    void timing(GenerationTimingObservation) override {}
};

struct Run {
    std::vector<TokenId> ids;
    SpeculativeStats speculative;
    std::chrono::steady_clock::time_point submitted, finished;
};

Run generate(Engine& engine, const std::vector<TokenId>& prompt, std::uint32_t tokens = kTokens) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.allow_prefix_reuse      = false;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    request.output.raw                        = true;
    Run out;
    out.submitted = std::chrono::steady_clock::now();
    QuietSink sink;
    auto handle = engine.submit(engine.prepare_tokens(prompt, false), request, OutputConsumerMode::Streaming,
                                GenerationObservationOptions{.live_timings = true});
    auto result     = handle.wait(&sink, CancellationView([] { return false; }));
    out.ids         = std::move(result.generated_token_ids);
    out.speculative = result.speculative;
    out.finished    = std::chrono::steady_clock::now();
    return out;
}

// One Engine's requests, one at a time, with the digest of every round's logits.
struct Sitting {
    std::vector<Run> runs;
    std::uint64_t digest = 0, rounds = 0, peer_experts = 0;
};

// `after`: more work on the same Engine once the sitting's own requests are done (the digest no longer runs).
Sitting sit(const EngineOptions& options, const std::vector<std::vector<TokenId>>& prompts,
            const std::function<void(Engine&)>& after = {}) {
    Sitting out;
    const std::uint64_t peer_before = om::PeerMissService::process_served_experts();
    Engine engine(options);
    Program::probe_round_logits(true);
    for (const auto& prompt : prompts) { out.runs.push_back(generate(engine, prompt)); }
    out.digest = Program::process_logit_digest();
    out.rounds = Program::process_logit_rounds();
    Program::probe_round_logits(false);
    out.peer_experts = om::PeerMissService::process_served_experts() - peer_before;
    if (after) { after(engine); }
    return out;
}

// `got` against `reference`, bit for bit, the peer serving `got`; the reference ran without the peer, or with it when
// `reference_peer` (two arrangements of the peer compared).
void same_sitting(const char* reference_name, const Sitting& reference, const char* name, const Sitting& got,
                  bool reference_peer = false) {
    const std::string label = std::string(name) + " against " + reference_name;
    bool ids = reference.runs.size() == got.runs.size();
    for (std::size_t i = 0; ids && i < got.runs.size(); ++i) {
        ids = reference.runs[i].ids == got.runs[i].ids && got.runs[i].ids.size() == kTokens;
    }
    expect(ids, label + ": the same " + std::to_string(kTokens) + " greedy ids for every prompt");
    bool speculation = reference.runs.size() == got.runs.size();
    for (std::size_t i = 0; speculation && i < got.runs.size(); ++i) {
        const SpeculativeStats& a = reference.runs[i].speculative;
        const SpeculativeStats& b = got.runs[i].speculative;
        speculation = a.rounds == b.rounds && a.drafted_tokens == b.drafted_tokens &&
                      a.accepted_tokens == b.accepted_tokens && a.fallback_steps == b.fallback_steps &&
                      a.accepted_per_position == b.accepted_per_position;
    }
    expect(speculation, label + ": the same MTP rounds, drafts and acceptances");
    std::printf("%s: %llu rounds, logits digest %016llx; %s: %llu rounds, logits digest %016llx\n", reference_name,
                static_cast<unsigned long long>(reference.rounds), static_cast<unsigned long long>(reference.digest), name,
                static_cast<unsigned long long>(got.rounds), static_cast<unsigned long long>(got.digest));
    expect(got.rounds > 0 && reference.rounds == got.rounds && reference.digest == got.digest,
           label + ": every round's logits are the same, bit for bit");
    std::printf("%s: %llu experts served by the peer\n", name, static_cast<unsigned long long>(got.peer_experts));
    expect(got.peer_experts > 0, std::string(name) + ": the peer served at least one expert");
    if (reference_peer) {
        expect(reference.peer_experts > 0, std::string(reference_name) + ": the peer served it too");
    } else {
        expect(reference.peer_experts == 0, std::string(reference_name) + ": no peer served it");
    }
}

// NINFER_PEER_DECODE for the Engines built while it lives.
class PeerDecode {
public:
    PeerDecode() {
        if (setenv("NINFER_PEER_DECODE", "1", 1) != 0) { throw std::runtime_error("setenv NINFER_PEER_DECODE"); }
    }
    PeerDecode(const PeerDecode&)            = delete;
    PeerDecode& operator=(const PeerDecode&) = delete;
    ~PeerDecode() { (void)unsetenv("NINFER_PEER_DECODE"); }
};

// Environment variables for the Engines built while it lives (read when a Program is planned and built).
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name) {
        if (setenv(name, value.c_str(), 1) != 0) { throw std::runtime_error(std::string("setenv ") + name); }
    }
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ~ScopedEnv() { (void)unsetenv(name_); }

private:
    const char* name_;
};

// MTP verifications: the CPU miss service against the peer, and the peer again with the decode clock on.
void verification_case(const std::string& artifact, const std::string& library) {
    std::puts("-- verification: MTP 3, the CPU miss service against the peer");
    const std::vector<std::vector<TokenId>> prompts = {synthetic(700, 1), synthetic(1'500, 2)};
    EngineOptions cpu                               = base_options(artifact, 1, 3);
    cpu.flash_next.cpu_verify_misses                = true;
    const Sitting reference                         = sit(cpu, prompts);
    bool verified = true;
    for (const Run& run : reference.runs) { verified = verified && run.speculative.rounds > 0; }
    expect(verified, "CPU miss service: every prompt ran MTP verifications");
    EngineOptions peer = base_options(artifact, 1, 3);
    with_peer(peer, library);
    same_sitting("CPU miss service", reference, "peer", sit(peer, prompts));
    // NINFER_DECODE_STAGES=1 marks the rounds' stages on the device clock and changes nothing they compute; nor does the
    // peer library's stage split (NINFER_PEER_NARROW_PROFILE, which the decode report prints with them).
    const ScopedEnv clock("NINFER_DECODE_STAGES", "1");
    const ScopedEnv profile("NINFER_PEER_NARROW_PROFILE", "1");
    same_sitting("CPU miss service", reference, "peer with the decode clock", sit(peer, prompts));
    // The peer library's narrow switches (read when it opens): the column template fitted to the call's widest expert,
    // and each column of x across the link once. Where and how the peer moves the bytes changes, not what it computes.
    const ScopedEnv fit("NINFER_PEER_NARROW_FIT", "1");
    {
        const ScopedEnv once("NINFER_PEER_GATHER_ONCE", "1");
        same_sitting("CPU miss service", reference, "peer with NINFER_PEER_NARROW_FIT and NINFER_PEER_GATHER_ONCE",
                     sit(peer, prompts));
    }
    // The narrow call's input in one launch (each column cast once to the entries' A8 planes, the control words copied).
    const ScopedEnv fused("NINFER_PEER_FUSED_INPUT", "1");
    same_sitting("CPU miss service", reference, "peer with NINFER_PEER_NARROW_FIT and NINFER_PEER_FUSED_INPUT",
                 sit(peer, prompts));
    // The peer's own kernels answer the requests (queued ahead of each, NINFER_PEER_ARMED), the host the ones they leave.
    const ScopedEnv armed("NINFER_PEER_ARMED", "1");
    same_sitting("CPU miss service", reference,
                 "peer with NINFER_PEER_NARROW_FIT, NINFER_PEER_FUSED_INPUT and NINFER_PEER_ARMED", sit(peer, prompts));
    // serve.sh's mixer and routing options (--hc-int8, --moe-fused-route, moe-precast-input, shared-expert-stream),
    // then with NINFER_L2_PREFETCH_NEXT=1 and =2 (joined after the layer's combine, or at the next layer's fork):
    // while a layer waits for the peer the next layer's mixers and router are read into L2 on a side stream, and
    // nothing they compute changes.
    EngineOptions served                     = peer;
    served.flash_next.hc_int8                = true;
    served.flash_next.moe_fused_route        = true;
    served.flash_next.moe_precast_input      = true;
    served.flash_next.shared_expert_stream   = true;
    std::puts("-- sitting: peer with serve.sh's mixer options");
    const Sitting served_reference           = sit(served, prompts);
    // The forward prefetches only on a primary whose L2 holds a layer's weights (32 MiB or more: the RTX 4090's 72, not
    // the V100's 6).
    int l2 = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0) != cudaSuccess) { throw std::runtime_error("L2 size"); }
    for (const char* mode : {"1", "2"}) {
        const ScopedEnv prefetch("NINFER_L2_PREFETCH_NEXT", mode);
        const std::string name     = std::string("the same with NINFER_L2_PREFETCH_NEXT=") + mode;
        std::printf("-- sitting: %s\n", name.c_str());
        const std::uint64_t before = Forward::process_prefetches();
        Sitting prefetched;
        try {
            prefetched = sit(served, prompts);
        } catch (const std::exception& error) { // the other mode still runs
            expect(false, name + ": " + error.what());
            continue;
        }
        const std::uint64_t made   = Forward::process_prefetches() - before;
        same_sitting("peer with serve.sh's mixer options", served_reference, name.c_str(), prefetched,
                     /*reference_peer=*/true);
        std::printf("%s: %llu prefetches (L2 %d MiB)\n", name.c_str(), static_cast<unsigned long long>(made), l2 >> 20);
        if (l2 >= (32 << 20)) {
            expect(made > 0, name + ": the layers waiting for the peer prefetched the next");
        } else {
            expect(made == 0, name + ": no prefetch on a primary whose L2 holds no layer");
        }
    }
}

// Plain decode rounds: the primary alone against the peer under NINFER_PEER_DECODE=1.
void decode_case(const std::string& artifact, const std::string& library) {
    std::puts("-- decode: no drafts, the primary alone against the peer (NINFER_PEER_DECODE=1)");
    const std::vector<std::vector<TokenId>> prompts = {synthetic(700, 1), synthetic(1'500, 2)};
    const Sitting reference                         = sit(base_options(artifact, 2, 0), prompts);
    const PeerDecode decode;
    EngineOptions peer = base_options(artifact, 2, 0);
    with_peer(peer, library);
    // Then, on the peer's Engine, two requests at once: rounds of two rows hand the peer their misses too. Which
    // rounds the two share depends on timing, so their ids are compared (a row's logits are those of its lane
    // alone), not the digest.
    Run first, second;
    std::uint64_t served = 0;
    const auto two_rows  = [&](Engine& engine) {
        const std::uint64_t before = om::PeerMissService::process_served_experts();
        std::thread a([&] { first = generate(engine, prompts[0]); });
        std::thread b([&] { second = generate(engine, prompts[1]); });
        a.join();
        b.join();
        served = om::PeerMissService::process_served_experts() - before;
    };
    same_sitting("primary alone", reference, "peer", sit(peer, prompts, two_rows));
    expect(first.submitted < second.finished && second.submitted < first.finished, "two rows: the requests overlapped");
    expect(first.ids == reference.runs[0].ids && second.ids == reference.runs[1].ids,
           "two rows with the peer: each request's ids are those of the request alone on the primary");
    std::printf("two rows: %llu experts served by the peer\n", static_cast<unsigned long long>(served));
    expect(served > 0, "two rows: the peer served at least one expert");
}

// The prompt's last logits of `on` against `off`: normwise relative difference (finite), and the two top-1 ids.
struct LogitsGap {
    double normwise = 0.0;
    bool finite     = true;
    std::size_t top_on = 0, top_off = 0;
};
LogitsGap logits_gap(const std::vector<std::uint16_t>& on, const std::vector<std::uint16_t>& off) {
    const auto value = [](std::uint16_t h) { return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16)); };
    LogitsGap g;
    double d2 = 0.0, r2 = 0.0;
    for (std::size_t i = 0; i < off.size(); ++i) {
        const double a = value(on[i]), b = value(off[i]);
        g.finite = g.finite && std::isfinite(a);
        d2 += (a - b) * (a - b);
        r2 += b * b;
        if (b > value(off[g.top_off])) { g.top_off = i; }
        if (a > value(on[g.top_on])) { g.top_on = i; }
    }
    g.normwise = r2 > 0.0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
    return g;
}

// A wide prompt with the peer, without the flag and with it (NINFER_PEER_PREFILL_RESIDENT 0, 50 and 100): the peer's
// wide entry serves only the flagged runs, the resident share only where it is set, and the prompt's last logits stay
// close to the run without the flag.
void prefill_case(const std::string& artifact, const std::string& library) {
    std::puts("-- prefill: a 9,000-token prompt with the peer, without NINFER_PEER_PREFILL=1 and with it at resident "
              "shares 0, 50 and 100");
    const std::vector<std::vector<TokenId>> prompt = {synthetic(9'000, 3)};
    EngineOptions options = base_options(artifact, 1, 0);
    options.max_context   = 16384;
    options.kv_capacity   = KvCapacityPolicy::explicit_capacity(16384);
    with_peer(options, library);
    // sit() probes while its requests run: the prompt's last logits are read then, and every round's digest.
    struct Run {
        std::vector<std::uint16_t> logits;
        std::uint64_t wide = 0, resident = 0, interleaved = 0;
        Sitting sitting;
    };
    const auto run = [&] {
        const std::uint64_t wide = om::PeerMissService::process_wide_columns();
        const std::uint64_t resident = om::PeerMissService::process_resident_pairs();
        const std::uint64_t interleaved = Forward::process_interleaved_calls();
        Sitting sitting = sit(options, prompt);
        return Run{Program::process_prompt_logits(), om::PeerMissService::process_wide_columns() - wide,
                   om::PeerMissService::process_resident_pairs() - resident,
                   Forward::process_interleaved_calls() - interleaved, std::move(sitting)};
    };
    const Run off = run();
    expect(off.wide == 0, "without NINFER_PEER_PREFILL the peer computed no wide call");
    expect(!off.logits.empty(), "the prompt's logits without the flag were read");
    const ScopedEnv flag("NINFER_PEER_PREFILL", "1");
    for (const int percent : {0, 50, 100}) {
        const ScopedEnv share("NINFER_PEER_PREFILL_RESIDENT", std::to_string(percent));
        const Run on            = run();
        const std::string label = "NINFER_PEER_PREFILL_RESIDENT=" + std::to_string(percent);
        std::printf("%s: %llu packed columns of wide calls on the peer, %llu resident pairs among them; the widest layer "
                    "call so far %d (pieces of %s)\n",
                    label.c_str(), static_cast<unsigned long long>(on.wide), static_cast<unsigned long long>(on.resident),
                    om::PeerMissService::process_widest_wide_call(),
                    std::getenv("NINFER_PEER_PREFILL_PIECE") != nullptr ? std::getenv("NINFER_PEER_PREFILL_PIECE") : "4096");
        expect(on.wide > 0, label + ": the peer computed the wide calls' experts");
        expect(percent == 0 ? on.resident == 0 : on.resident > 0,
               label + (percent == 0 ? ": no resident pair was handed" : ": resident pairs were handed"));
        expect(om::PeerMissService::process_widest_wide_call() >= 4096,
               "a wide layer call handed the peer 4,096 packed columns or more");
        expect(on.logits.size() == off.logits.size(), label + ": the prompt's logits were read");
        if (on.logits.size() != off.logits.size()) { continue; }
        const LogitsGap g = logits_gap(on.logits, off.logits);
        std::printf("%s: prompt logits against the run without the flag: normwise %.3e (bound %.3e); top-1 %zu and %zu\n",
                    label.c_str(), g.normwise, 40.0 * 0x1p-8, g.top_on, g.top_off);
        expect(g.finite && g.normwise <= 40.0 * 0x1p-8,
               label + ": the prompt's logits are within 40 * 2^-8 of the run without NINFER_PEER_PREFILL");
        expect(on.interleaved == 0, label + ": no call ran in halves without NINFER_PEER_PREFILL_INTERLEAVE");
    }
    // NINFER_PEER_PREFILL_INTERLEAVE: the wide calls in interleaved halves (1) against the same halves in sequence
    // (2), at resident shares 0 and 50. The prompt's two calls (8,192 columns in halves of 4,096; 808 in halves of 448
    // and 360) both run in halves. The prompt's logits, every round's logits (the decode reads the KV, GDN, PLE and
    // pooled state the prompt left) and the ids are the same bit for bit, and within 40 * 2^-8 of the run without the
    // flag.
    for (const int percent : {0, 50}) {
        const ScopedEnv share("NINFER_PEER_PREFILL_RESIDENT", std::to_string(percent));
        const auto halves = [&](const char* mode) {
            const ScopedEnv interleave("NINFER_PEER_PREFILL_INTERLEAVE", mode);
            return run();
        };
        const Run sequence      = halves("2");
        const Run overlap       = halves("1");
        const std::string label = "NINFER_PEER_PREFILL_RESIDENT=" + std::to_string(percent) + ", in halves";
        std::printf("%s: %llu calls in halves interleaved, %llu in sequence; %llu packed columns on the peer\n",
                    label.c_str(), static_cast<unsigned long long>(overlap.interleaved),
                    static_cast<unsigned long long>(sequence.interleaved), static_cast<unsigned long long>(overlap.wide));
        expect(overlap.interleaved == 2 && sequence.interleaved == 2, label + ": both prompt calls ran in halves");
        expect(overlap.wide > 0 && overlap.wide == sequence.wide && overlap.resident == sequence.resident,
               label + ": the peer was handed the same columns and resident pairs either way");
        expect(!overlap.logits.empty() && overlap.logits == sequence.logits,
               label + ": the prompt's logits interleaved are those in sequence, bit for bit");
        const Sitting& a = sequence.sitting;
        const Sitting& b = overlap.sitting;
        std::printf("%s: in sequence %llu rounds, digest %016llx; interleaved %llu rounds, digest %016llx\n",
                    label.c_str(), static_cast<unsigned long long>(a.rounds), static_cast<unsigned long long>(a.digest),
                    static_cast<unsigned long long>(b.rounds), static_cast<unsigned long long>(b.digest));
        expect(a.runs.size() == 1 && b.runs.size() == 1 && a.runs[0].ids.size() == kTokens &&
                   a.runs[0].ids == b.runs[0].ids,
               label + ": the same " + std::to_string(kTokens) + " greedy ids interleaved and in sequence");
        expect(b.rounds > 0 && a.rounds == b.rounds && a.digest == b.digest,
               label + ": every round's logits interleaved are those in sequence, bit for bit");
        if (overlap.logits.size() != off.logits.size()) { continue; }
        const LogitsGap g = logits_gap(overlap.logits, off.logits);
        std::printf("%s: prompt logits against the run without the flag: normwise %.3e (bound %.3e); top-1 %zu and %zu\n",
                    label.c_str(), g.normwise, 40.0 * 0x1p-8, g.top_on, g.top_off);
        expect(g.finite && g.normwise <= 40.0 * 0x1p-8,
               label + ": the prompt's logits are within 40 * 2^-8 of the run without NINFER_PEER_PREFILL");
    }
    // NINFER_SM89_WIDE_TC: the wide Q8_0 experts of an sm_89 card (the primary's, or the peer library's when the
    // V100 is the primary) on the int8 tensor-core route give the narrow route's bits: the prompt's logits, every
    // decode round's logits and the ids are identical with the route off and on, with the peer's prefill in
    // interleaved halves and without it.
    const auto same_run = [&](const std::string& label, const Run& off_run, const Run& on_run) {
        const Sitting& a = off_run.sitting;
        const Sitting& b = on_run.sitting;
        std::printf("%s: route off %llu rounds, digest %016llx; on %llu rounds, digest %016llx\n", label.c_str(),
                    static_cast<unsigned long long>(a.rounds), static_cast<unsigned long long>(a.digest),
                    static_cast<unsigned long long>(b.rounds), static_cast<unsigned long long>(b.digest));
        expect(!on_run.logits.empty() && on_run.logits == off_run.logits,
               label + ": the prompt's logits with the route are those without, bit for bit");
        expect(a.runs.size() == 1 && b.runs.size() == 1 && a.runs[0].ids == b.runs[0].ids && b.rounds > 0 &&
                   a.rounds == b.rounds && a.digest == b.digest,
               label + ": every decode round's logits and the ids with the route are those without, bit for bit");
    };
    const auto routes = [&](const std::string& label) {
        Run off_run, on_run;
        {
            const ScopedEnv route("NINFER_SM89_WIDE_TC", "0");
            off_run = run();
        }
        {
            const ScopedEnv route("NINFER_SM89_WIDE_TC", "1");
            on_run = run();
        }
        same_run(label, off_run, on_run);
    };
    {
        const ScopedEnv interleave("NINFER_PEER_PREFILL_INTERLEAVE", "1");
        routes("NINFER_SM89_WIDE_TC with the peer's prefill in interleaved halves");
    }
    const ScopedEnv peer_off("NINFER_PEER_PREFILL", "0");
    routes("NINFER_SM89_WIDE_TC without the peer's prefill");
}

// A wide prompt call whose frame lend is refused (ExpertResidency::refuse_lends: no RAM slot for a write-back) takes
// the static route, with NINFER_PEER_PREFILL off and on (interleaved halves and NINFER_SM89_WIDE_TC, as the server runs
// it). The prompt's logits stay within 40 * 2^-8 of the lent call's, and the refusal costs no expert its record: the
// same prompt, lent afterwards on the same Engine, gives the logits and ids of an Engine that refused nothing, bit for
// bit without the flag (with it, within the same bound: the peer's share follows the primary's residency).
void refused_lend_case(const std::string& artifact, const std::string& library) {
    std::puts("-- refused lend: a 1,100-token prompt on the static route, then lent, with NINFER_PEER_PREFILL 0 and 1");
    const std::vector<TokenId> prompt = synthetic(1'100, 6);
    EngineOptions options             = base_options(artifact, 1, 0);
    with_peer(options, library);
    struct Answer {
        std::vector<TokenId> ids;
        std::vector<std::uint16_t> logits;
        std::uint64_t digest = 0;
    };
    const auto ask = [&](Engine& engine) {
        Program::probe_round_logits(true);
        Answer out;
        out.ids    = generate(engine, prompt).ids;
        out.digest = Program::process_logit_digest();
        out.logits = Program::process_prompt_logits();
        Program::probe_round_logits(false);
        return out;
    };
    for (const char* on : {"0", "1"}) {
        const ScopedEnv flag("NINFER_PEER_PREFILL", on);
        const ScopedEnv halves("NINFER_PEER_PREFILL_INTERLEAVE", on);
        const ScopedEnv route("NINFER_SM89_WIDE_TC", on);
        const std::string label = std::string("refused lend, NINFER_PEER_PREFILL=") + on;
        Answer reference;
        {
            Engine engine(options);
            reference = ask(engine);
        }
        Engine engine(options);
        constexpr std::uint32_t kRefusals = 100;
        (void)ExpertResidency::refuse_lends(kRefusals);
        const Answer refused = ask(engine);
        expect(ExpertResidency::refuse_lends(0) < kRefusals, label + ": the prompt asked for a lend and was refused");
        const Answer lent = ask(engine);
        expect(!reference.logits.empty() && refused.logits.size() == reference.logits.size(),
               label + ": the prompts' logits were read");
        if (reference.logits.empty() || refused.logits.size() != reference.logits.size()) { continue; }
        const LogitsGap g = logits_gap(refused.logits, reference.logits);
        std::printf("%s: prompt logits against the lent call: normwise %.3e (bound %.3e); top-1 %zu and %zu\n",
                    label.c_str(), g.normwise, 40.0 * 0x1p-8, g.top_on, g.top_off);
        expect(g.finite && g.normwise <= 40.0 * 0x1p-8, label + ": the static route's logits are the lent call's");
        if (std::string(on) == "0") {
            // Without the peer's prefill the routes are placement invariant: any expert whose record the refusal lost
            // (or left in a frame the table no longer names) changes these bits.
            expect(lent.ids == reference.ids && lent.logits == reference.logits && lent.digest == reference.digest,
                   label + ": afterwards the same prompt, lent, gives an untouched Engine's logits and ids, bit for bit");
            continue;
        }
        // With it, which experts the peer computes (its sums rounded to BF16) follows what the primary holds, which the
        // refused prompt and its decode changed: the bound of the lent call's logits instead.
        const LogitsGap after = logits_gap(lent.logits, reference.logits);
        std::printf("%s: afterwards, lent, against an untouched Engine: normwise %.3e (bound %.3e); top-1 %zu and %zu\n",
                    label.c_str(), after.normwise, 40.0 * 0x1p-8, after.top_on, after.top_off);
        expect(lent.logits.size() == reference.logits.size() && after.finite && after.normwise <= 40.0 * 0x1p-8,
               label + ": afterwards the same prompt, lent, gives an untouched Engine's logits within the bound");
    }
}

// The peer leg's bench (--bench): with NINFER_PEER_PREFILL=1, in calls of 16,384 columns, on a 12 GiB expert cache (as
// the 4090 holds about 37% of the experts at a 469k context), a 17,000-token prompt that loads the peer's cache (one
// full call), then the measured 33,000-token prompt (two full calls and a short one), one generated token each (decode
// promotions would take the RAM slots the next prompt's lend needs), at NINFER_PEER_PREFILL_RESIDENT 0, 50 and 100, an
// Engine each. The figures are the request lines' peer prefill clauses (the Engine's diagnostics): the prompt's prefill
// time, the primary's idle time at the joins, the peer's leg and its idle time (split wait and idle). With
// NINFER_PEER_PREFILL_INTERLEAVE in the environment (ctest's ninfer_peer_qwen4_prefill_interleave_bench_test sets 1)
// the calls run in halves. The case checks that the peer computed wide calls of 16,384 packed columns (8,192 in
// halves, the full calls then in halves) and that the prompt's logits are finite.
void bench_case(const std::string& artifact, const std::string& library) {
    const char* mode    = std::getenv("NINFER_PEER_PREFILL_INTERLEAVE");
    const bool halves   = mode != nullptr && *mode != '\0' && std::string(mode) != "0";
    const int widest_at = halves ? 8000 : 16000;
    std::printf("-- bench: a 17,000-token prompt (the peer's cache), then a 33,000-token one, with NINFER_PEER_PREFILL=1 "
                "in calls of 16,384 columns%s, at resident shares 0, 50 and 100\n",
                halves ? " in halves (NINFER_PEER_PREFILL_INTERLEAVE)" : "");
    EngineOptions options                 = base_options(artifact, 1, 0);
    options.max_context                   = 40960;
    options.kv_capacity                   = KvCapacityPolicy::explicit_capacity(40960);
    options.flash_next.expert_cache_bytes = 12ULL << 30;
    with_peer(options, library);
    const ScopedEnv flag("NINFER_PEER_PREFILL", "1");
    for (const int percent : {0, 50, 100}) {
        const ScopedEnv share("NINFER_PEER_PREFILL_RESIDENT", std::to_string(percent));
        const std::uint64_t before      = om::PeerMissService::process_wide_columns();
        const std::uint64_t interleaved = Forward::process_interleaved_calls();
        {
            Engine engine(options);
            Program::probe_round_logits(true);
            (void)generate(engine, synthetic(17'000, 5), 1);
            (void)generate(engine, synthetic(33'000, 4), 1);
            Program::probe_round_logits(false);
        }
        const std::uint64_t wide  = om::PeerMissService::process_wide_columns() - before;
        const std::uint64_t calls = Forward::process_interleaved_calls() - interleaved;
        const auto logits         = Program::process_prompt_logits();
        const std::string label   = "bench, NINFER_PEER_PREFILL_RESIDENT=" + std::to_string(percent);
        std::printf("%s: %llu packed columns on the peer, the widest layer call %d, %llu calls in halves\n",
                    label.c_str(), static_cast<unsigned long long>(wide), om::PeerMissService::process_widest_wide_call(),
                    static_cast<unsigned long long>(calls));
        expect(wide > 0 && om::PeerMissService::process_widest_wide_call() >= widest_at,
               label + ": the peer computed wide calls of about " + std::to_string(halves ? 8192 : 16384) +
                   " packed columns");
        // The prompts' three calls of 16,384 columns at least (a short tail of fewer than 512 runs whole).
        expect(halves ? calls >= 3 : calls == 0,
               label + (halves ? ": the full calls ran in halves" : ": no call ran in halves"));
        bool finite = !logits.empty();
        for (const std::uint16_t h : logits) {
            finite = finite && std::isfinite(std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16));
        }
        expect(finite, label + ": the prompt's logits are finite");
    }
}

void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error)); }
}

// What needs no model: the service names what is wrong with its peer before it serves anything.
void refusals(const std::string& library) {
    std::puts("-- the peer miss service's refusals");
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    const om::MoeShape shape = om::kQwen4A3bShape;
    const QType format       = QType::GGML_REC_Q6_K_Q6_K;
    const std::uint64_t stride = (om::record_geometry(format, shape).bytes + 255) / 256 * 256;
    std::vector<std::uint8_t> records(stride * 4);
    const auto open = [&](const std::string& device, const std::string& file) -> std::string {
        om::PeerMissService::Options options;
        options.device  = device;
        options.library = file;
        options.experts = 4;
        options.shape   = shape;
        try {
            const om::PeerMissService service({{records.data(), stride, format}}, options);
        } catch (const std::exception& error) { return error.what(); }
        return {};
    };
    const auto refused = [&](const std::string& why, const char* part, const char* what) {
        std::printf("   %s\n", why.c_str());
        expect(why.find(part) != std::string::npos, what);
    };
    refused(open("0", library), "is the device the model runs on", "the primary is refused as its own peer");
    refused(open("no such gpu", library), "names no CUDA device", "a name no device has is refused");
    refused(open("99", library), "names no CUDA device", "an ordinal past the devices is refused");
    int devices = 0;
    cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    if (devices >= 2) {
        refused(open(kPeer, "/nonexistent/libninfer_peer_experts.so"), "cannot open the peer library",
                "a library that cannot be opened is refused, with its path");
    } else {
        std::puts("   one CUDA device: the library check needs a second one");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const char* artifact = std::getenv("NINFER_TEST_QWEN4EXP_ARTIFACT");
        const char* library  = std::getenv("NINFER_TEST_PEER_LIBRARY");
        const bool model     = artifact != nullptr && artifact[0] != '\0';
        const bool peer      = library != nullptr && library[0] != '\0';
        const bool bench     = argc >= 2 && std::string(argv[1]) == "--bench";
        const bool refused   = argc >= 2 && std::string(argv[1]) == "--refused-lend";
        const bool prefill   = bench || refused || (argc >= 2 && std::string(argv[1]) == "--prefill");
        if (prefill && !model) {
            std::puts("SKIP: the prefill case needs NINFER_TEST_QWEN4EXP_ARTIFACT (a Qwen4-35B-A3B artifact) and "
                      "NINFER_TEST_PEER_LIBRARY; it was not run");
            return 77;
        }
        if (!prefill) { refusals(peer ? library : "libninfer_peer_experts.so"); }
        if (!model) {
            if (!g_ok) { return 1; }
            std::puts("SKIP: the verification and decode cases need NINFER_TEST_QWEN4EXP_ARTIFACT (a Qwen4-35B-A3B "
                      "artifact) and NINFER_TEST_PEER_LIBRARY; they were not run");
            return 77;
        }
        if (!peer) {
            std::puts("FAIL: NINFER_TEST_PEER_LIBRARY does not name the peer library (libninfer_peer_experts.so of "
                      "the other architecture's build)");
            return 1;
        }
        int devices = 0;
        cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
        if (devices < 2) {
            std::printf("FAIL: the peer needs a second CUDA device; this process sees %d\n", devices);
            return 1;
        }
        if (bench) {
            bench_case(artifact, library);
        } else if (refused) {
            refused_lend_case(artifact, library);
        } else if (prefill) {
            prefill_case(artifact, library);
        } else {
            verification_case(artifact, library);
            decode_case(artifact, library);
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::puts(g_ok ? "ninfer_peer_qwen4_forward_test: ok" : "FAIL: ninfer_peer_qwen4_forward_test");
    return g_ok ? 0 : 1;
}
