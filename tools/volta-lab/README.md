# Volta lab probes

Small standalone checks behind statements in [the Volta port notes](../../docs/maintainer/volta-port.md) and in
source comments. They are not part of the build.

| File | What it checks |
|---|---|
| `probes/bf16_check.cu` | The add-and-shift FP32 to BF16 round-to-nearest-even of `src/ops/common/bf16_round.cuh` against `__float2bfloat16_rn` on every binary32 value. |
| `probes/swiglu_check.cu` | The branch-free SiLU of the role-split Q6_K expert kernels against `canon::silu_c` on every binary32 value. |
| `probes/hmma_exact.cu` | Whether a Volta tensor-core product is exact: single products are, a sum of four is truncated towards zero. |
| `qsa_det.py` | Writes a copy of `attention_wide_hmma.cu` whose quad kernel builds its union with one thread, as a fixed-order reference for bit comparison. |
| `make_qsa_ins.py` | Writes a copy of the same kernel with extra instructions of one class in every tile (`-DQSA_INS=n`), to price instruction classes in place. |

Build a probe for the card it is about, from the repository root:

```bash
nvcc -O3 -std=c++20 -arch=sm_70 -DNINFER_SM70=1 -Isrc -Iinclude tools/volta-lab/probes/bf16_check.cu -o bf16_check
```
