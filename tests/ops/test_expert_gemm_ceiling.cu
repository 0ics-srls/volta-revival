// The wide expert shape's ceiling on this build's card (device 0): a micro-bench with Qwen4-35B-A3B's experts as Swift
// Q8 stores them (Q8_0 gate and up [512 x 2048] each and down [2048 x 512]: 3,145,728 weights, 3,342,336 bytes, so
// one expert and column is 2 * 3,145,728 = 6.29 MFLOP), 256 experts with n columns each (n = 64, 256, 1024; 8 routes
// a column), each timed with events after a warm-up run:
//   today    moe_experts_narrow over the Q8_0 records in VRAM, the route a wide call takes (sm_89: the dp4a kernels;
//            sm_70: the FP16 tensor-core block kernels, then the role-split ones)
//   new      (not sm_70) the same call with NINFER_SM89_WIDE_TC=1: the int8 tensor-core route, the same bits
//   dequant  every record's Q8_0 blocks to FP16 rows: what a dequantise-once route reads and writes per call
//   hgemm    cuBLAS FP16 GEMMs of the same shapes (gate/up [1024 x 2048] by [2048 x n], down [2048 x 512] by
//            [512 x n]), batched over the experts, FP32 accumulation and FP16 accumulation: the tensor-core ceiling
//   igemm    cuBLAS int8 GEMMs of the same shapes with int32 accumulation: the integer ceiling (no block scales)
// Pairs per second and TFLOPS are printed; the checks are that every call ran and its outputs are finite.

#include "core/tensor.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH = kShape.hidden, kI = kShape.intermediate, kExperts = 256, kTopK = 8;
constexpr std::size_t kWeights = 3ULL * kH * kI; // an expert's
constexpr double kFlopPerPair  = 2.0 * static_cast<double>(kWeights);
constexpr int kRuns            = 3;

void cuda_ok(cudaError_t e, const char* what) { check(e == cudaSuccess, std::string("CUDA ") + what + ": " + cudaGetErrorString(e)); }
void cublas_ok(cublasStatus_t s, const char* what) { check(s == CUBLAS_STATUS_SUCCESS, std::string("cuBLAS ") + what); }

struct Buffer {
    void* p = nullptr;
    explicit Buffer(std::size_t bytes) { cuda_ok(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Buffer() { (void)cudaFree(p); }
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;
    template <class T>
    T* as() const {
        return static_cast<T*>(p);
    }
};

// One Q8_0 block (an FP16 scale, 32 int8 codes) to 32 FP16 values, a block a thread.
__global__ void dequant_q8_0_kernel(const std::uint8_t* __restrict__ records, std::uint64_t stride, std::uint64_t blocks,
                                    std::uint64_t blocks_per_record, __half* __restrict__ out) {
    const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= blocks) { return; }
    const std::uint64_t record = b / blocks_per_record, in = b % blocks_per_record;
    const std::uint8_t* block  = records + record * stride + in * 34;
    const float scale          = __half2float(*reinterpret_cast<const __half*>(block)); // 2-byte aligned
    __half* o         = out + b * 32;
    for (int j = 0; j < 32; ++j) { o[j] = __float2half(scale * static_cast<float>(static_cast<std::int8_t>(block[2 + j]))); }
}

// Pseudo-random operands, on the device: FP16 values of about `scale`, and int8 codes.
__device__ std::uint32_t mix32(std::uint64_t i) {
    std::uint64_t z = (i + 0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL;
    z               = (z ^ (z >> 31)) * 0x94D049BB133111EBULL;
    return static_cast<std::uint32_t>(z >> 32);
}
__global__ void fill_half_kernel(__half* out, std::uint64_t count, float scale) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = __float2half(scale * (static_cast<float>(mix32(i) % 2001U) * 1e-3F - 1.0F)); }
}
__global__ void fill_int8_kernel(std::int8_t* out, std::uint64_t count) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = static_cast<std::int8_t>(static_cast<int>(mix32(i) % 255U) - 127); }
}
void fill_half(void* out, std::size_t count, float scale) {
    fill_half_kernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(static_cast<__half*>(out), count, scale);
    cuda_ok(cudaDeviceSynchronize(), "fill");
}
void fill_int8(void* out, std::size_t count) {
    fill_int8_kernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(static_cast<std::int8_t*>(out), count);
    cuda_ok(cudaDeviceSynchronize(), "fill");
}

// Milliseconds per run of `body` on `s`, after one warm-up run.
double time_ms(cudaStream_t s, const std::function<void()>& body) {
    body();
    cuda_ok(cudaStreamSynchronize(s), "warm-up");
    cudaEvent_t a = nullptr, b = nullptr;
    cuda_ok(cudaEventCreate(&a), "cudaEventCreate");
    cuda_ok(cudaEventCreate(&b), "cudaEventCreate");
    cuda_ok(cudaEventRecord(a, s), "cudaEventRecord");
    for (int r = 0; r < kRuns; ++r) { body(); }
    cuda_ok(cudaEventRecord(b, s), "cudaEventRecord");
    cuda_ok(cudaEventSynchronize(b), "cudaEventSynchronize");
    float ms = 0.0F;
    cuda_ok(cudaEventElapsedTime(&ms, a, b), "cudaEventElapsedTime");
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    return static_cast<double>(ms) / kRuns;
}

void report(const char* card, int n, const char* route, double ms) {
    const double pairs = static_cast<double>(kExperts) * n;
    std::printf("%s | n %4d | %-34s | %8.3f ms | %6.2f M pairs/s | %6.1f TFLOPS\n", card, n, route, ms, pairs / ms * 1e-3,
                pairs * kFlopPerPair / ms * 1e-9);
}

bool finite_bf16(const void* device, std::size_t count) {
    std::vector<std::uint16_t> host(count);
    cuda_ok(cudaMemcpy(host.data(), device, count * 2, cudaMemcpyDeviceToHost), "download");
    return std::all_of(host.begin(), host.end(), [](std::uint16_t h) { return std::isfinite(bf16_value(h)); });
}

bool finite_half(const void* device, std::size_t count) {
    std::vector<__half> host(count);
    cuda_ok(cudaMemcpy(host.data(), device, count * 2, cudaMemcpyDeviceToHost), "download");
    return std::all_of(host.begin(), host.end(), [](__half h) { return std::isfinite(__half2float(h)); });
}

int run() {
    cuda_ok(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp prop{};
    cuda_ok(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    const char* card = prop.name;
    std::mt19937 rng(256);
    const QType format     = QType::GGML_REC_Q8_0_Q8_0;
    const auto geometry    = om::record_geometry(format, kShape);
    const std::size_t stride = (geometry.bytes + 255) / 256 * 256;
    check(geometry.bytes == kWeights / 32 * 34, "a Swift Q8 record is not 3 * 2048 * 512 values in Q8_0 blocks");
    std::printf("%s: an expert is %zu weights, %llu bytes as Q8_0, %.2f MFLOP a column\n", card, kWeights,
                static_cast<unsigned long long>(geometry.bytes), kFlopPerPair * 1e-6);
    // Every expert's record: one random record, copied (the timing does not depend on the values).
    const auto record = random_record(format, rng, kShape);
    Buffer frames(stride * kExperts);
    for (int e = 0; e < kExperts; ++e) {
        cuda_ok(cudaMemcpy(frames.as<std::uint8_t>() + stride * static_cast<std::size_t>(e), record.data(), record.size(),
                           cudaMemcpyHostToDevice),
                "upload of a record");
    }
    std::vector<std::int32_t> table(kExperts);
    for (int e = 0; e < kExperts; ++e) { table[static_cast<std::size_t>(e)] = e; }
    Buffer frame_table(kExperts * 4);
    cuda_ok(cudaMemcpy(frame_table.p, table.data(), table.size() * 4, cudaMemcpyHostToDevice), "upload of the frame table");
    cudaStream_t s = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "cudaStreamCreate");
    cublasHandle_t blas = nullptr;
    cublas_ok(cublasCreate(&blas), "cublasCreate");
    cublas_ok(cublasSetStream(blas, s), "cublasSetStream");
    std::normal_distribution<float> normal(0.0F, 1.0F);

    for (const int n : {64, 256, 1024}) {
        // today: T columns, column t routed to experts (8 t + k) mod 256, so each expert has n columns.
        const int T = kExperts * n / kTopK, entries = kTopK * T;
        {
            std::vector<std::uint16_t> x(static_cast<std::size_t>(kH) * T);
            for (auto& v : x) { v = bf16_bits(normal(rng)); }
            std::vector<std::int32_t> ids(static_cast<std::size_t>(entries));
            std::vector<float> weights(ids.size(), 1.0F / kTopK);
            for (int i = 0; i < entries; ++i) { ids[static_cast<std::size_t>(i)] = i % kExperts; }
            Buffer dx(x.size() * 2), dids(ids.size() * 4), dweights(weights.size() * 4), dgate(static_cast<std::size_t>(T) * 4);
            cuda_ok(cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "upload of x");
            cuda_ok(cudaMemcpy(dids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "upload of the ids");
            cuda_ok(cudaMemcpy(dweights.p, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice), "upload of the weights");
            const int max_jobs = std::min(kExperts, entries);
            Buffer dispatch_bytes(ops::moe_dispatch_bytes(kExperts, entries));
            ops::MoeDispatch dispatch = ops::carve_moe_dispatch(dispatch_bytes.p, kExperts, entries);
            ops::MoeRouting routing{Tensor(dids.p, DType::I32, {kTopK, T}), Tensor(dweights.p, DType::FP32, {kTopK, T}),
                                    Tensor(dgate.p, DType::FP32, {T})};
            ops::moe_dispatch(routing, kExperts, dispatch, nullptr, s);
            Buffer outputs(static_cast<std::size_t>(kH) * entries * 2);
            Buffer workspace(ops::moe_experts_narrow_workspace_bytes(kShape, max_jobs, entries, T, false));
            ops::MoeExpertSource source;
            source.format        = format;
            source.frame_base    = frames.as<const std::uint8_t>();
            source.frames        = frame_table.as<const std::int32_t>();
            source.host_records  = frames.as<const std::uint8_t>();
            source.record_stride = stride;
            const Tensor xt(dx.p, DType::BF16, {kH, T});
            Tensor out(outputs.p, DType::BF16, {kH, entries});
            const auto today = [&] {
                ops::moe_experts_narrow(kShape, xt, dispatch, source, kTopK, max_jobs, workspace.p, out, s);
            };
            const bool sm70 = om::hmma::enabled();
            report(card, n, sm70 ? "today: sm_70 FP16 block kernels" : "today: dp4a kernels", time_ms(s, today));
            check(finite_bf16(outputs.p, static_cast<std::size_t>(kH) * entries), "today's outputs are not finite");
            if (sm70) {
                om::hmma::enable_q8_role_split(true);
                report(card, n, "today: sm_70 role-split kernels", time_ms(s, today));
                om::hmma::enable_q8_role_split(false);
                check(finite_bf16(outputs.p, static_cast<std::size_t>(kH) * entries), "the role-split outputs are not finite");
            } else {
                // NINFER_SM89_WIDE_TC=1: the int8 tensor-core route (its workspace is the narrow route's and more).
                check(setenv("NINFER_SM89_WIDE_TC", "1", 1) == 0, "setenv NINFER_SM89_WIDE_TC");
                Buffer wide_workspace(ops::moe_experts_narrow_workspace_bytes(kShape, max_jobs, entries, T, false));
                const auto wide = [&] {
                    ops::moe_experts_narrow(kShape, xt, dispatch, source, kTopK, max_jobs, wide_workspace.p, out, s);
                };
                report(card, n, "new: int8 tensor-core route", time_ms(s, wide));
                check(setenv("NINFER_SM89_WIDE_TC", "0", 1) == 0, "setenv NINFER_SM89_WIDE_TC");
                check(finite_bf16(outputs.p, static_cast<std::size_t>(kH) * entries), "the new route's outputs are not finite");
            }
        }
        // dequant, then the FP16 GEMMs over the dequantised rows (gate and up rows first, then down's).
        Buffer rows(kWeights * kExperts * 2);
        const std::uint64_t per_record = kWeights / 32, blocks = per_record * kExperts;
        const auto dequant = [&] {
            dequant_q8_0_kernel<<<static_cast<unsigned>((blocks + 255) / 256), 256, 0, s>>>(
                frames.as<const std::uint8_t>(), stride, blocks, per_record, rows.as<__half>());
            cuda_ok(cudaGetLastError(), "the dequantisation");
        };
        report(card, n, "dequant Q8_0 -> FP16 (every expert)", time_ms(s, dequant));
        Buffer bx(static_cast<std::size_t>(kH) * n * kExperts * 2), bgu(2ULL * kI * n * kExperts * 2),
            bh(static_cast<std::size_t>(kI) * n * kExperts * 2), bd(static_cast<std::size_t>(kH) * n * kExperts * 2);
        fill_half(bx.p, static_cast<std::size_t>(kH) * n * kExperts, 1.0F);
        fill_half(bh.p, static_cast<std::size_t>(kI) * n * kExperts, 0.1F);
        const auto* w = rows.as<const __half>();
        const auto hgemm = [&](cublasComputeType_t compute) {
            const float alpha32 = 1.0F, beta32 = 0.0F;
            const __half alpha16 = __float2half(1.0F), beta16 = __float2half(0.0F);
            const bool f16      = compute == CUBLAS_COMPUTE_16F;
            const void* alpha   = f16 ? static_cast<const void*>(&alpha16) : static_cast<const void*>(&alpha32);
            const void* beta    = f16 ? static_cast<const void*>(&beta16) : static_cast<const void*>(&beta32);
            cublas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * kI, n, kH, alpha, w, CUDA_R_16F, kH,
                                                 static_cast<long long>(kWeights), bx.p, CUDA_R_16F, kH,
                                                 static_cast<long long>(kH) * n, beta, bgu.p, CUDA_R_16F, 2 * kI,
                                                 2LL * kI * n, kExperts, compute, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                      "the gate/up GEMMs");
            cublas_ok(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, kH, n, kI, alpha,
                                                 w + 2ULL * kI * kH, CUDA_R_16F, kI, static_cast<long long>(kWeights),
                                                 bh.p, CUDA_R_16F, kI, static_cast<long long>(kI) * n, beta, bd.p,
                                                 CUDA_R_16F, kH, static_cast<long long>(kH) * n, kExperts, compute,
                                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                      "the down GEMMs");
        };
        report(card, n, "hgemm FP16, FP32 accumulation", time_ms(s, [&] { hgemm(CUBLAS_COMPUTE_32F); }));
        check(finite_half(bd.p, static_cast<std::size_t>(kH) * n * kExperts), "the hgemm outputs are not finite");
        report(card, n, "hgemm FP16, FP16 accumulation", time_ms(s, [&] { hgemm(CUBLAS_COMPUTE_16F); }));
        // igemm: int8 operands of the same shapes (the codes of every row; x and h as random int8).
        Buffer iw(kWeights * kExperts), ix(static_cast<std::size_t>(kH) * n * kExperts),
            ih(static_cast<std::size_t>(kI) * n * kExperts), igu(2ULL * kI * n * kExperts * 4),
            id(static_cast<std::size_t>(kH) * n * kExperts * 4);
        fill_int8(iw.p, kWeights * kExperts);
        fill_int8(ix.p, static_cast<std::size_t>(kH) * n * kExperts);
        fill_int8(ih.p, static_cast<std::size_t>(kI) * n * kExperts);
        const std::int32_t one = 1, zero = 0;
        const auto igemm = [&] {
            const cublasStatus_t a = cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * kI, n, kH, &one, iw.p, CUDA_R_8I, kH, static_cast<long long>(kWeights),
                ix.p, CUDA_R_8I, kH, static_cast<long long>(kH) * n, &zero, igu.p, CUDA_R_32I, 2 * kI, 2LL * kI * n,
                kExperts, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            const cublasStatus_t b = cublasGemmStridedBatchedEx(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, kH, n, kI, &one, iw.as<std::int8_t>() + 2ULL * kI * kH, CUDA_R_8I, kI,
                static_cast<long long>(kWeights), ih.p, CUDA_R_8I, kI, static_cast<long long>(kI) * n, &zero, id.p,
                CUDA_R_32I, kH, static_cast<long long>(kH) * n, kExperts, CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublas_ok(a == CUBLAS_STATUS_SUCCESS ? b : a, "the int8 GEMMs");
        };
        report(card, n, "igemm int8, int32 accumulation", time_ms(s, igemm));
    }
    cublas_ok(cublasDestroy(blas), "cublasDestroy");
    cuda_ok(cudaStreamDestroy(s), "cudaStreamDestroy");
    std::puts("expert GEMM ceiling: ok");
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
