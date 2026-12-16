// The int8 tensor-core route of wide Q8_0 calls at Qwen4-35B-A3B's shape (NINFER_SM89_WIDE_TC=1, wide_expert_q8.h)
// against the narrow route (the flag off) on device 0: moe_experts_narrow over random Q8_0 records in VRAM, the same
// call with the flag off and on, the outputs equal bit for bit. Calls of 64 experts with n = 1, 17, 64, 256 and 1,024
// columns each (a call of 8 columns, below the route's 64; at 17 a call below wide::kAllWideColumns; then calls with
// every expert wide); uneven calls where some experts have no column and a few have 1 to 8 (they stay on the narrow
// route beside the wide ones); and the same through the stage kernel (the records in mapped host memory, staged in passes of 16 jobs). sm_70 builds have
// no integer tensor cores: there the route is never on, and the test is skipped (77).

#include "core/tensor.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert_q8.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH = kShape.hidden, kExperts = 64, kTopK = 8;

void cuda_ok(cudaError_t e, const char* what) { check(e == cudaSuccess, std::string("CUDA ") + what + ": " + cudaGetErrorString(e)); }

struct Buffer {
    void* p = nullptr;
    explicit Buffer(std::size_t bytes) { cuda_ok(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)), "cudaMalloc"); }
    ~Buffer() { (void)cudaFree(p); }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
};

template <class T>
void upload(void* device, const std::vector<T>& host) {
    cuda_ok(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

void set_route(bool on) { check(setenv("NINFER_SM89_WIDE_TC", on ? "1" : "0", 1) == 0, "setenv NINFER_SM89_WIDE_TC"); }

// The experts' records: in VRAM (frame e at e) and in mapped pinned host memory.
struct Bank {
    std::uint64_t stride = 0;
    Buffer* frames       = nullptr;
    std::uint8_t* host   = nullptr;
    std::uint8_t* mapped = nullptr;
};

// One call: x [H, T] and each column's kTopK distinct experts; the outputs of moe_experts_narrow with the route
// off and on. `staged`: the records from mapped host memory through the stage kernel, in passes of 16 jobs.
void compare(const Bank& bank, const std::vector<std::vector<int>>& routes, std::mt19937& rng, bool staged,
             const std::string& name) {
    const int T = static_cast<int>(routes.size()), entries = kTopK * T;
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kH) * T);
    for (auto& v : x) { v = bf16_bits(normal(rng)); }
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
    for (const auto& column : routes) {
        for (const int e : column) {
            ids.push_back(e);
            weights.push_back(1.0F / kTopK);
        }
    }
    Buffer dx(x.size() * 2), dids(ids.size() * 4), dweights(weights.size() * 4), dgate(static_cast<std::size_t>(T) * 4);
    upload(dx.p, x);
    upload(dids.p, ids);
    upload(dweights.p, weights);
    const int max_jobs = std::min(kExperts, entries);
    Buffer dispatch_bytes(ops::moe_dispatch_bytes(kExperts, entries));
    ops::MoeDispatch dispatch = ops::carve_moe_dispatch(dispatch_bytes.p, kExperts, entries);
    ops::MoeRouting routing{Tensor(dids.p, DType::I32, {kTopK, T}), Tensor(dweights.p, DType::FP32, {kTopK, T}),
                            Tensor(dgate.p, DType::FP32, {T})};
    ops::moe_dispatch(routing, kExperts, dispatch, nullptr, nullptr);
    std::vector<std::int32_t> table(kExperts, staged ? -1 : 0);
    if (!staged) { std::iota(table.begin(), table.end(), 0); }
    Buffer frame_table(kExperts * 4);
    upload(frame_table.p, table);
    Buffer staging(bank.stride * 16);
    ops::MoeExpertSource source;
    source.format        = QType::GGML_REC_Q8_0_Q8_0;
    source.frame_base    = static_cast<const std::uint8_t*>(bank.frames->p);
    source.frames        = static_cast<const std::int32_t*>(frame_table.p);
    source.host_records  = staged ? bank.mapped : static_cast<const std::uint8_t*>(bank.frames->p);
    source.record_stride = bank.stride;
    if (staged) {
        source.staging_base  = static_cast<std::uint8_t*>(staging.p);
        source.staging_slots = 16;
    }
    const Tensor xt(dx.p, DType::BF16, {kH, T});
    const auto run = [&](bool on) {
        set_route(on);
        Buffer outputs(static_cast<std::size_t>(kH) * entries * 2);
        cuda_ok(cudaMemset(outputs.p, 0xFF, static_cast<std::size_t>(kH) * entries * 2), "cudaMemset");
        Buffer workspace(ops::moe_experts_narrow_workspace_bytes(kShape, max_jobs, entries, T, false));
        Tensor out(outputs.p, DType::BF16, {kH, entries});
        ops::moe_experts_narrow(kShape, xt, dispatch, source, kTopK, max_jobs, workspace.p, out, nullptr);
        cuda_ok(cudaDeviceSynchronize(), "the experts");
        std::vector<std::uint16_t> host(static_cast<std::size_t>(kH) * entries);
        cuda_ok(cudaMemcpy(host.data(), outputs.p, host.size() * 2, cudaMemcpyDeviceToHost), "download");
        return host;
    };
    const auto narrow = run(false);
    const auto wide   = run(true);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < narrow.size(); ++i) { differ += narrow[i] != wide[i] ? 1 : 0; }
    std::vector<int> counts(kExperts, 0);
    for (const int e : ids) { ++counts[static_cast<std::size_t>(e)]; }
    const int empty = static_cast<int>(std::count(counts.begin(), counts.end(), 0));
    const int few   = static_cast<int>(std::count_if(counts.begin(), counts.end(), [](int c) { return c > 0 && c <= 8; }));
    std::printf("%s: %d columns, %d experts without one, %d with 1 to 8, the widest %d: %zu of %zu outputs differ\n",
                name.c_str(), T, empty, few, *std::max_element(counts.begin(), counts.end()), differ, narrow.size());
    check(differ == 0, name + ": the int8 tensor-core route's outputs are not the narrow route's bit for bit");
}

// Columns routed round-robin: each of the 64 experts gets exactly n columns.
std::vector<std::vector<int>> even(int n) {
    const int T = kExperts * n / kTopK;
    std::vector<std::vector<int>> routes(static_cast<std::size_t>(std::max(T, 1)));
    for (int t = 0; t < static_cast<int>(routes.size()); ++t) {
        for (int k = 0; k < kTopK; ++k) { routes[static_cast<std::size_t>(t)].push_back((t * kTopK + k) % kExperts); }
    }
    return routes;
}

// T columns over skewed popularity: experts 0..9 never routed, 10..13 rarely (a few columns each), the rest by a
// decaying weight.
std::vector<std::vector<int>> uneven(int T, std::mt19937& rng) {
    std::vector<double> weight(kExperts, 0.0);
    for (int e = 14; e < kExperts; ++e) { weight[static_cast<std::size_t>(e)] = 1.0 / (1.0 + 0.1 * (e - 14)); }
    std::discrete_distribution<int> pick(weight.begin(), weight.end());
    std::vector<std::vector<int>> routes(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) {
        auto& column = routes[static_cast<std::size_t>(t)];
        if (t % 97 == 0) { column.push_back(10 + (t / 97) % 4); } // the rare experts
        while (static_cast<int>(column.size()) < kTopK) {
            const int e = pick(rng);
            if (std::find(column.begin(), column.end(), e) == column.end()) { column.push_back(e); }
        }
    }
    return routes;
}

int run() {
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    set_route(true);
    if (!om::wide_q8::enabled()) {
        std::puts("SKIP: this build has no int8 tensor-core route (sm_70)");
        return 77;
    }
    std::mt19937 rng(8902);
    const QType format = QType::GGML_REC_Q8_0_Q8_0;
    const auto geometry = om::record_geometry(format, kShape);
    Bank bank;
    bank.stride = (geometry.bytes + 255) / 256 * 256;
    Buffer frames(bank.stride * kExperts);
    bank.frames = &frames;
    cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&bank.host), bank.stride * kExperts, cudaHostAllocMapped), "cudaHostAlloc");
    cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&bank.mapped), bank.host, 0), "cudaHostGetDevicePointer");
    for (int e = 0; e < kExperts; ++e) {
        const auto record = random_record(format, rng, kShape);
        std::copy(record.begin(), record.end(), bank.host + bank.stride * static_cast<std::size_t>(e));
    }
    cuda_ok(cudaMemcpy(frames.p, bank.host, bank.stride * kExperts, cudaMemcpyHostToDevice), "upload of the records");
    for (const int n : {1, 17, 64, 256, 1024}) { compare(bank, even(n), rng, false, "n = " + std::to_string(n)); }
    for (const int T : {300, 2000}) { compare(bank, uneven(T, rng), rng, false, "uneven, T = " + std::to_string(T)); }
    compare(bank, uneven(2000, rng), rng, true, "uneven, T = 2000, staged in passes of 16 jobs");
    cudaFreeHost(bank.host);
    set_route(false);
    std::puts("wide Q8_0 route: bit for bit the narrow route's, ok");
    return 0;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    try {
        return run();
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
