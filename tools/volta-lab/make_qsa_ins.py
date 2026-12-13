#!/usr/bin/env python3
"""make_qsa_ins.py SRC DST: copy of attention_wide_hmma.cu whose quad kernel runs extra work in every active tile, selected by
-DQSA_INS=n (results go to an unused pad so nothing is optimised away). Prices instruction classes in place.
1: 8 more LDS.128 (the K chunks again)   2: 64 more PRMT   3: a 5-step warp shuffle max chain   4: 32 more HMMA (8 products)
5: one more __syncthreads() a tile (all warps)   6: 16 more FP32 multiplies in a dependent chain   7: 64 independent FMUL
8: 4 more LDS.128 of the Q rows   9: 16 more 4-byte LDS (V words)"""
import sys
s = open(sys.argv[1]).read()
a = s.index("    wide_attention_hmma_quad_kernel(")
k = s[a:]
def rep(old, new):
    global k
    assert k.count(old) == 1, (k.count(old), old)
    k = k.replace(old, new)
rep("            const int u_slot = *exponent_slot;", r"""#ifdef QSA_INS
            {
                unsigned sink = 0U; float fs = 1.0f;
#if QSA_INS == 1
#pragma unroll
                for (int c = 0; c < 8; ++c) { const uint4 kw = *reinterpret_cast<const uint4*>(kbase + c * 16); sink ^= kw.x ^ kw.y ^ kw.z ^ kw.w; }
#elif QSA_INS == 2
                { unsigned t[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) { t[c] = __float_as_uint(score[c]); }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) { t[c] = __byte_perm(t[c], t[(c + 1) & 7], 0x5140 + r); sink ^= __byte_perm(t[c], 0x64646464u, 0x7362); } } }
#elif QSA_INS == 3
                { float v = score[0];
#pragma unroll
                for (int o2 = 16; o2 > 0; o2 >>= 1) { v = fmaxf(v, __shfl_xor_sync(FullMask, v, o2)); } sink = __float_as_uint(v); }
#elif QSA_INS == 4
                { float d2[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { d2[e] = score[e]; }
                const unsigned x0 = __float_as_uint(score[0]) & 0x3fff3fffu, x1 = __float_as_uint(score[1]) & 0x3fff3fffu;
#pragma unroll
                for (int w = 0; w < 8; ++w) { hmma<false>(d2, x0, x1, x1, x0); }
                sink = __float_as_uint(d2[0] + d2[2] + d2[4] + d2[6]); }
#elif QSA_INS == 6
#pragma unroll
                for (int c = 0; c < 16; ++c) { fs = fs * score[c & 7] + 1.0f; }
                sink = __float_as_uint(fs);
#elif QSA_INS == 7
                { float t[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) { t[c] = score[c] * score[(c + r) & 7]; }
#pragma unroll
                    for (int c = 0; c < 8; c += 4) { sink ^= __float_as_uint(t[c]) ^ __float_as_uint(t[c + 1]) ^ __float_as_uint(t[c + 2]) ^ __float_as_uint(t[c + 3]); } } }
#elif QSA_INS == 8
#pragma unroll
                for (int c = 0; c < 4; ++c) { const uint4 qw = *reinterpret_cast<const uint4*>(qptr[2 * c]); sink ^= qw.x ^ qw.y ^ qw.z ^ qw.w; }
#elif QSA_INS == 9
#pragma unroll
                for (int c = 0; c < 16; ++c) { sink ^= *reinterpret_cast<const unsigned*>(vbase + ((8 * (c & 7)) ^ vflip) + (c >> 3) * (4 * kQuadKvLd)); }
#endif
                if (lane == 0) { *reinterpret_cast<unsigned*>(k_pad(15)) = sink; }
            }
#endif
            const int u_slot = *exponent_slot;""")
rep("        if (more && warp == 1) { exponent_request(nsc); }", """#if defined(QSA_INS) && QSA_INS == 5
        __syncthreads();
#endif
        if (more && warp == 1) { exponent_request(nsc); }""")
open(sys.argv[2], 'w').write(s[:a] + k)
