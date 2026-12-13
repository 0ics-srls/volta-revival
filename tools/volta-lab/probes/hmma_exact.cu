// Is one HMMA product exact? d = c + sum_k a_k * b_k for chosen FP16 operands, against the same sum in double.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
// One warp a case. in: [case][0..3] a (4 halves, the row's four k), [4..7] b (4 halves, the column's four k), acc in facc.
__global__ void k(const uint16_t* in, const float* facc, float* out, int cases) {
    const int c = blockIdx.x; if (c >= cases) return;
    const int lane = threadIdx.x;
    // Every thread gets the same A row and the same B column: all 64 outputs of each quadpair are the same sum.
    const uint32_t a0 = in[c * 8 + 0] | (uint32_t(in[c * 8 + 1]) << 16), a1 = in[c * 8 + 2] | (uint32_t(in[c * 8 + 3]) << 16);
    // row.col: A[m][k] row-major (thread holds its row's 4 k); B col-major: thread holds its column's 4 k.
    const uint32_t b0 = in[c * 8 + 4] | (uint32_t(in[c * 8 + 5]) << 16), b1 = in[c * 8 + 6] | (uint32_t(in[c * 8 + 7]) << 16);
    float d[8]; for (int e = 0; e < 8; ++e) d[e] = facc[c];
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    if (lane == 0) out[c] = d[0];
}
static uint16_t f2h(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static double h2d(uint16_t u) { __half h; memcpy(&h, &u, 2); return (double)__half2float(h); }
int main() {
    const int N = 1 << 16;
    std::mt19937 rng(7);
    uint16_t* din; float *dacc, *dout; CK(cudaMalloc(&din, N * 16)); CK(cudaMalloc(&dacc, N * 4)); CK(cudaMalloc(&dout, N * 4));
    std::vector<uint16_t> in(N * 8); std::vector<float> acc(N), out(N);
    struct Case { const char* name; int terms; int bmode; int accmode; };
    // bmode 0: b = integer -127..127; 1: b = 1024 + (0..255); 2: b = subnormal (0..255) * 2^-24; 3: b = 128 * 2^-24 exactly
    // accmode 0: acc 0; 1: acc = large (about 500x a product)
    const Case cs[] = {{"1 term, b int8, acc 0", 1, 0, 0}, {"1 term, b 1024+u, acc 0", 1, 1, 0}, {"1 term, b subnormal u, acc 0", 1, 2, 0},
                       {"4 terms, b int8, acc 0", 4, 0, 0}, {"4 terms, b 1024+u, acc 0", 4, 1, 0}, {"4 terms, b subnormal u, acc 0", 4, 2, 0},
                       {"4 terms, b subnormal u, acc large", 4, 2, 1}, {"4 terms, b = 128*2^-24, acc large", 4, 3, 1}, {"4 terms, b int8, acc large", 4, 0, 1},
                       {"4 terms, b 1024+u, acc large", 4, 1, 1}};
    for (const Case& cse : cs) {
        std::vector<double> exact(N);
        for (int c = 0; c < N; ++c) {
            double s = 0.0, mag = 0.0;
            for (int t = 0; t < 4; ++t) {
                uint16_t a = 0, b = 0;
                if (t < cse.terms) {
                    a = f2h((float)((rng() % 2047) + 1) / 2048.0f * ldexpf(1.0f, (int)(rng() % 9))); // 11-bit positive, as PV's A
                    const int u = (int)(rng() % 255) + 1;
                    b = cse.bmode == 0 ? f2h((float)(u - 128)) : cse.bmode == 1 ? f2h(1024.0f + u) : cse.bmode == 2 ? (uint16_t)u : (uint16_t)128;
                }
                in[c * 8 + t] = a; in[c * 8 + 4 + t] = b;
                s += h2d(a) * h2d(b); mag += fabs(h2d(a) * h2d(b));
            }
            acc[c] = cse.accmode ? (float)(mag * (300.0 + rng() % 400)) : 0.0f;
            exact[c] = (double)acc[c] + s;
        }
        CK(cudaMemcpy(din, in.data(), N * 16, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dacc, acc.data(), N * 4, cudaMemcpyHostToDevice));
        k<<<N, 32>>>(din, dacc, dout, N); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), dout, N * 4, cudaMemcpyDeviceToHost));
        int same_rn = 0, below = 0, above = 0; double worst_ulp = 0, mean_ulp = 0;
        for (int c = 0; c < N; ++c) {
            const float rn = (float)exact[c];
            same_rn += out[c] == rn;
            const double ulp = fabs((double)nextafterf(rn, INFINITY) - (double)rn);
            const double e = ((double)out[c] - exact[c]) / ulp;
            below += e < -0.5; above += e > 0.5; worst_ulp = fmax(worst_ulp, fabs(e)); mean_ulp += e;
        }
        printf("%-36s: == round-to-nearest %6.2f%%, error mean %+.3f ulp, worst %.2f ulp, >0.5 ulp low %5.2f%% high %5.2f%%\n", cse.name, 100.0 * same_rn / N, mean_ulp / N, worst_ulp,
               100.0 * below / N, 100.0 * above / N);
    }
    return 0;
}
