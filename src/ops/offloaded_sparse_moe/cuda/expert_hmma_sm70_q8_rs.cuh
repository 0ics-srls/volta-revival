// Written for the V100 + RTX 4090 pairing (0ics-srls/volta-revival, branch v100-4090).
//
// Role-split fused Q8_0 expert kernels for sm_70 (included inside expert_hmma_sm70.cu's anonymous namespace, after
// expert_hmma_sm70_q6_rs.cuh, whose tile, constants, HMMA role, barrier schedule and epilogues they share): the
// q6_rs_kernel design with Q8_0 staging. A 256-value super-block of a Q8_0 row is eight 34-byte blocks (an FP16 scale
// d, then 32 int8 codes q; weight = d q), 272 bytes, and a row is a whole number of them from a 16-byte aligned start,
// so the raw chunks need no skew handling. 272 bytes a row do not fit the shared memory beside the operand buffers
// (sm_70's 96 KiB), so the raw area holds half a super-block at a time: chunks 0..8 (bytes 0..143: blocks 0..3) and
// then chunks 8..16 (bytes 128..271: blocks 4..7), nine a row. A staging thread takes its row's nine chunks into
// registers at the start of each half and decodes the half's four K steps (one block each) from there; the next
// half's chunks are loaded from global memory right after the take and stored once every row has been taken (the
// barrier after the half's second step). The weights are d q in FP16, as the Q8_0 block kernels decode them
// (decode_q8_block_f16): q exactly (an 0x64 exponent byte, minus 1152), times d.
//
// Used by the peer library's wide entry (NINFER_PEER_PREFILL; hmma::enable_q8_role_split), where the V100 computes
// a wide call's experts and the Q8_0 block kernels left it short of its tensor cores; elsewhere only with
// NINFER_SM70_MOE_Q8_RS=1.

constexpr int kQ8RsRawLd   = 9;   // uint4s a row of the raw area: half a super-block (odd: 4-way access)
constexpr int kQ8RsSmemK   = (kRsBufs * (kRsABuf + kRsBBuf) + kRsRows * kQ8RsRawLd) * 16;
constexpr int kQ8RsSmem    = (kQ8RsSmemK > kRsSmemC ? kQ8RsSmemK : kRsSmemC) + kRsCols * 4;
static_assert(kQ8RsSmem <= 96 * 1024, "one CTA's shared memory on sm_70");

template <bool GateUp>
__global__ void __launch_bounds__(kRsThreads, 1)
    q8_rs_kernel(const __half* __restrict__ x_f16, MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                 const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags, int base,
                 int top_k, float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_Q8_0>; // 272
    constexpr int kK      = GateUp ? kHidden : kIntermediate;
    constexpr int kSteps  = kK / 32;
    constexpr int kHalves = kSteps / 4;
    constexpr int kSupers = kK / 256;
    constexpr int kRowB   = kSb * kSupers;
    static_assert(kRowB % 16 == 0 && kSb % 16 == 0, "Q8_0 rows and super-blocks start on 16-byte boundaries");
    const int job = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const int pass0 = static_cast<int>(blockIdx.y) * kRsCols;
    if (pass0 >= count) { return; }

    // Row r of the tile starts at rows0 + r * kRowB, plus up_delta for the gate/up tile's up half (r >= 64).
    const int m0               = static_cast<int>(blockIdx.x) * (GateUp ? kRsRows / 2 : kRsRows);
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* rows0  = record + (GateUp ? 0U : g.down_offset) + static_cast<std::size_t>(m0) * kRowB;
    const long up_delta        = GateUp ? static_cast<long>(g.up_offset) - static_cast<long>(kRsRows / 2) * kRowB : 0L;

    extern __shared__ __align__(16) unsigned char smem[];
    uint4* As   = reinterpret_cast<uint4*>(smem);
    uint4* Bs   = As + kRsBufs * kRsABuf;
    uint4* raw4 = Bs + kRsBufs * kRsBBuf;
    float* Cs   = reinterpret_cast<float*>(smem);
    std::int32_t* out_col = reinterpret_cast<std::int32_t*>(smem + kQ8RsSmemK);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    for (int pass = pass0; pass < count; pass += static_cast<int>(gridDim.y) * kRsCols) {
        const int n = min(kRsCols, count - pass);
        if (warp < kRsMmaWarps) {
            // ---------------- HMMA role (q6_rs_kernel's) ----------------
            const int wm = warp & 1, wn = warp >> 1;
            const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
            const int qm = qp & 1, qn = qp >> 1;
            const uint4* a0 = As + rs_perm(wm * 64 + qm * 8 + pos);
            const uint4* b0 = Bs + rs_perm(wn * 64 + qn * 8 + pos);
            const int nin   = min(4, max(0, (n - wn * 64 + 15) >> 4));
            float acc[4][4][8];
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }
            __syncthreads(); // the raw area holds the first half super-block
            __syncthreads(); // buffers 0 and 1 hold K steps 0 and 1
            if (nin == 4) {
#pragma unroll 1
                for (int s = 0; s < kSteps; ++s) {
                    const uint4* a = a0 + (s & 3) * kRsABuf;
                    const uint4* b = b0 + (s & 3) * kRsBBuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 fa[4], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[i] = a[c * kRsALd + i * 16];
                            fb[i] = b[c * kRsBLd + i * 16];
                        }
#pragma unroll
                        for (int in = 0; in < 4; ++in)
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb[in].x, fb[in].y);
                                mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb[in].z, fb[in].w);
                            }
                    }
                    if (s & 1) { __syncthreads(); }
                }
            } else if (nin > 0) {
#pragma unroll 1
                for (int s = 0; s < kSteps; ++s) {
                    const uint4* a = a0 + (s & 3) * kRsABuf;
                    const uint4* b = b0 + (s & 3) * kRsBBuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 fa[4], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[i] = a[c * kRsALd + i * 16];
                            fb[i] = b[c * kRsBLd + i * 16];
                        }
#pragma unroll
                        for (int in = 0; in < 3; ++in) {
                            if (in < nin) {
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb[in].x, fb[in].y);
                                    mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb[in].z, fb[in].w);
                                }
                            }
                        }
                    }
                    if (s & 1) { __syncthreads(); }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < kSteps; s += 2) { __syncthreads(); }
            }
            const int row_a = (lane & 1) | (4 * hi), col_a = 2 * ((lane >> 1) & 1);
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                if (in < nin) {
#pragma unroll
                    for (int im = 0; im < 4; ++im)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                            const int c = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                            Cs[c * kRsCLd + r] = acc[im][in][e];
                        }
                }
            }
        } else {
            // ---------------- staging role ----------------
            const int ts = tid - kRsMmaWarps * 32; // decodes weight row ts
            const int lc = ts & 3, cg = ts >> 2;   // K slice and column group of this thread's activation loads
            const uint4* xq[4];
            bool live[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = cg + 32 * j;
                live[j]       = col < n;
                const int e   = first + pass + (live[j] ? col : 0);
                if constexpr (GateUp) {
                    const int token = dispatch.entries[e] / top_k;
                    xq[j] = reinterpret_cast<const uint4*>(x_f16 + static_cast<std::size_t>(token) * kHidden) + lc;
                } else {
                    xq[j] = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(
                                h_rows + static_cast<std::size_t>(e) * kIntermediate)) + lc;
                }
            }
            if constexpr (!GateUp) { out_col[ts] = ts < n ? __ldg(&dispatch.entries[first + pass + ts]) : 0; }
            uint4* a_dst0 = As + rs_perm(ts);
            uint4* b_dst0 = Bs + lc * kRsBLd + rs_perm(cg);
            // Raw staging of half h (chunks 8 (h % 2) .. + 9 of super-block h / 2) of every row: chunk g = ts + 128 i
            // of the half's 1,152 (row g / 9, chunk g % 9), so a warp instruction reads consecutive chunks of three or
            // four rows and stores them at consecutive raw slots.
            const auto raw_src = [&](int h, int i) -> const uint4* {
                const int chunk = ts + kRsRows * i, row = chunk / kQ8RsRawLd, part = chunk % kQ8RsRawLd;
                const std::uint8_t* p = rows0 + static_cast<std::size_t>(row) * kRowB + (row >= 64 ? up_delta : 0L) +
                                        (h >> 1) * kSb + (h & 1) * 128 + part * 16;
                return reinterpret_cast<const uint4*>(p);
            };
            uint4 rp[kQ8RsRawLd];
            const auto raw_load = [&](int h) {
#pragma unroll
                for (int i = 0; i < kQ8RsRawLd; ++i) { rp[i] = __ldg(raw_src(h, i)); }
            };
            const auto raw_store = [&]() {
#pragma unroll
                for (int i = 0; i < kQ8RsRawLd; ++i) { raw4[ts + kRsRows * i] = rp[i]; }
            };
            // Row ts's nine chunks of the current half as 36 words.
            std::uint32_t bk[4 * kQ8RsRawLd];
            const auto take_row = [&]() {
#pragma unroll
                for (int i = 0; i < kQ8RsRawLd; ++i) {
                    const uint4 ch = raw4[ts * kQ8RsRawLd + i];
                    bk[4 * i] = ch.x; bk[4 * i + 1] = ch.y; bk[4 * i + 2] = ch.z; bk[4 * i + 3] = ch.w;
                }
            };
            // 16-bit word k of the half (k even: the low half of word k / 2).
            const auto half_word = [&](int k) -> std::uint32_t { return (bk[k >> 1] >> (16 * (k & 1))) & 0xFFFFU; };
            uint4 xb[4];
            const auto x_load = [&]() {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xb[j] = live[j] ? __ldg(xq[j]) : make_uint4(0, 0, 0, 0);
                    xq[j] += 4;
                }
            };
            const __half2 bias = __float2half2_rn(1152.0F); // 1024 + 128: an int8 code from its 0x64 exponent byte
            raw_load(0);
            x_load();
            raw_store();
            __syncthreads();
#pragma unroll 1
            for (int h = 0; h < kHalves; ++h) {
                take_row();
                if (h + 1 < kHalves) { raw_load(h + 1); } // stored after the barrier that follows every row's take
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    // Block sub of the half: bytes 34 sub (the first half) or 8 + 34 sub (the second: chunk 8 is its
                    // first) of the nine chunks; 16-bit word w0 = 17 sub (+ 4) is its scale, the next 16 its codes.
                    const int w0 = (h & 1) == 0 ? 17 * sub : 4 + 17 * sub;
                    const std::uint32_t dbits = half_word(w0) * 0x10001U;
                    const __half2 d           = *reinterpret_cast<const __half2*>(&dbits);
                    uint4* a_dst = a_dst0 + (sub & 3) * kRsABuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) { // K slice c: codes 8 c .. 8 c + 7
                        uint4 o;
                        auto* o2 = reinterpret_cast<__half2*>(&o);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const std::uint32_t pair = half_word(w0 + 1 + 4 * c + p) ^ 0x8080U;
                            const std::uint32_t bits = __byte_perm(pair, 0x64646464U, 0x5140U);
                            o2[p] = __hmul2(d, __hsub2(*reinterpret_cast<const __half2*>(&bits), bias));
                        }
                        a_dst[c * kRsALd] = o;
                    }
                    uint4* b_dst = b_dst0 + (sub & 3) * kRsBBuf;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { b_dst[32 * j] = xb[j]; }
                    if (4 * h + sub + 1 < kSteps) { x_load(); }
                    // Every row of this half was taken before the barrier after sub-step 1: the next half's raw may go.
                    if (sub == 2 && h + 1 < kHalves) { raw_store(); }
                    if (sub & 1) { __syncthreads(); }
                }
            }
            __syncthreads(); // the HMMA warps' last step
        }
        __syncthreads(); // the result tile is whole
        if constexpr (GateUp) {
            const int u0 = m0;
            for (int idx = tid; idx < kRsCols * 8; idx += kRsThreads) {
                const int c = idx >> 3, k8 = (idx & 7) * 8;
                if (c < n) {
                    const float* col = Cs + c * kRsCLd + k8;
                    const float4 g0 = *reinterpret_cast<const float4*>(col), g1 = *reinterpret_cast<const float4*>(col + 4);
                    const float4 v0 = *reinterpret_cast<const float4*>(col + 64), v1 = *reinterpret_cast<const float4*>(col + 68);
                    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    const float uv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    float hv[8];
                    rs_silu8(gv, hv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { hv[i] = saturate_f16(canon::mul_rn(hv[i], uv[i])); }
                    uint4 packed;
                    auto* h2 = reinterpret_cast<__half2*>(&packed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { h2[i] = __floats2half2_rn(hv[2 * i], hv[2 * i + 1]); }
                    const std::size_t entry = static_cast<std::size_t>(first + pass + c);
                    auto* dst_h = reinterpret_cast<__half*>(h_rows + entry * kIntermediate) + u0 + k8;
                    *reinterpret_cast<uint4*>(dst_h) = packed;
                }
            }
        } else {
            for (int idx = tid; idx < kRsCols * 16; idx += kRsThreads) {
                const int c = idx >> 4, v = idx & 15;
                if (c < n) {
                    const float* col = Cs + c * kRsCLd + 8 * v;
                    const float4 f0 = *reinterpret_cast<const float4*>(col), f1 = *reinterpret_cast<const float4*>(col + 4);
                    uint4 packed;
                    auto* o = reinterpret_cast<std::uint16_t*>(&packed);
                    o[0] = canon::f32_to_bf16_rn(f0.x); o[1] = canon::f32_to_bf16_rn(f0.y);
                    o[2] = canon::f32_to_bf16_rn(f0.z); o[3] = canon::f32_to_bf16_rn(f0.w);
                    o[4] = canon::f32_to_bf16_rn(f1.x); o[5] = canon::f32_to_bf16_rn(f1.y);
                    o[6] = canon::f32_to_bf16_rn(f1.z); o[7] = canon::f32_to_bf16_rn(f1.w);
                    const int column = out_col[c];
                    reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(column) * kHidden + m0)[v] = packed;
                }
            }
        }
        __syncthreads(); // the next pass reuses the tile
    }
}
