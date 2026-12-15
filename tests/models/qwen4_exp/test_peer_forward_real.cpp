// The misses on a second GPU through the public Engine (FlashNextOptions::peer_device, the server's --peer-device):
// Qwen4-35B-A3B on device 0 with a 4 GiB expert cache and partial RAM residency, so that about four experts in five
// are misses, and the peer library of the other architecture on device 1 (NINFER_TEST_PEER_LIBRARY, which the
// component's `prove` action sets to the other build's libninfer_peer_experts.so).
//
//   verification  MTP 3: 32 greedy tokens with the CPU miss service (--cpu-verify-misses) and with the peer. The
//                 ids, the MTP rounds, drafts and acceptances, and every round's logits are the same, bit for bit.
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

#include "models/qwen4_exp/program/program.h"
#include "ninfer/engine.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <chrono>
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
using ninfer::models::qwen4_exp::Program;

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

Run generate(Engine& engine, const std::vector<TokenId>& prompt) {
    RequestOptions request;
    request.execution.requested_output_tokens = kTokens;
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

void same_sitting(const char* reference_name, const Sitting& reference, const char* name, const Sitting& got) {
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
    expect(reference.peer_experts == 0, std::string(reference_name) + ": no peer served it");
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

// MTP verifications: the CPU miss service against the peer.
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

int main() {
    try {
        const char* artifact = std::getenv("NINFER_TEST_QWEN4EXP_ARTIFACT");
        const char* library  = std::getenv("NINFER_TEST_PEER_LIBRARY");
        const bool model     = artifact != nullptr && artifact[0] != '\0';
        const bool peer      = library != nullptr && library[0] != '\0';
        refusals(peer ? library : "libninfer_peer_experts.so");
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
        verification_case(artifact, library);
        decode_case(artifact, library);
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::puts(g_ok ? "ninfer_peer_qwen4_forward_test: ok" : "FAIL: ninfer_peer_qwen4_forward_test");
    return g_ok ? 0 : 1;
}
