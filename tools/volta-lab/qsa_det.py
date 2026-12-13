#!/usr/bin/env python3
"""qsa_det.py SRC DST: probe-only copy of attention_wide_hmma.cu whose quad kernel builds its union in a fixed order
(one thread inserts and one thread places the sorted entries), so two builds can be compared bit for bit."""
import sys
s = open(sys.argv[1]).read()
a = s.index("    wide_attention_hmma_quad_kernel(")
k = s[a:]
def rep(old, new):
    global k
    assert k.count(old) == 1, (k.count(old), old)
    k = k.replace(old, new)
rep("        for (int i = tid; i < cw; i += kThreads) {\n            const int b  = listw[i];", "        for (int i = (tid == 0 ? 0 : cw); i < cw; ++i) {\n            const int b  = listw[i];")
rep("        for (int i = tid; i < ucount; i += kThreads) {\n            const std::uint8_t h = t_hi[i];", "        for (int i = (tid == 0 ? 0 : ucount); i < ucount; ++i) {\n            const std::uint8_t h = t_hi[i];")
open(sys.argv[2], 'w').write(s[:a] + k)
