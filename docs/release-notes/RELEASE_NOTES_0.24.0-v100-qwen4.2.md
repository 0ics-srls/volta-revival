# NInfer 0.24.0-v100-qwen4.2 (Tesla V100, Qwen4-35B-A3B)

One change after 0.24.0-v100-qwen4.1, for the same card and model; one binary target (`ninfer-serve`, `sm_70`).

## What changed

- **N-gram copy drafts with several lanes (v77).** `--ngram-draft-tokens` was refused above
  `--max-concurrency 1`, so a request alone on a multi-lane server decoded copied text (an edited file returned,
  a quoted tool result) at 346 tok/s against 568 on one lane. A multi-lane server now copies while a request
  decodes alone; requests that decode together take the batched rounds as before, which copy nothing. Greedy
  output is unchanged (the copy round is an exact verification).

## Recommended model file

Unsloth's `UD-Q6_K_XL` GGUF, converted directly with `python -m tools.convert --recipe qwen4_exp_gguf`. Against the
Q8_0 model it measures the same as the Q8_0 model with its experts re-encoded to Q6_K (mean KL divergence 0.0210
against 0.0203, same top token 94.15% against 94.12%, 201 against 198 tok/s over a 24-prompt decode set), and it needs
no re-encoding step. The figures below were measured with the re-encoded file; BENCHMARKS.md has the same tables for
the Unsloth file.

## Measured (the deployed server, 2026-12-11; NVMe context tier on)

Two lanes x 524,288 tokens, MTP 7, `--ngram-draft-tokens 15`, one request alone:

| prompt tokens | time to first token | prompt processing |
|---|---|---|
| 2.1K | 0.50 s | 4,236 tok/s |
| 8.0K | 1.30 s | 6,173 tok/s |
| 30.6K | 4.54 s | 6,750 tok/s |
| 60.0K | 8.50 s | 7,054 tok/s |
| 121.7K | 18.4 s | 6,626 tok/s |
| 260.1K | 49.6 s | 5,243 tok/s |
| 499.8K | 108.3 s | 4,614 tok/s |

Decode alone (tok/s): math 244, edit 569-570 (exact), code 203, story 138. One lane, the same hour: 30.6K
4.61 s, 260K 49.7 s, 500K 107.5 s; decode 244 / 568 / 205 / 138.

Two requests at once: 2 x 30K first tokens at 9.0 s, 77 tok/s each; 2 x 121K at 38.4 s, 64 tok/s each;
2 x 500K at 240 s, 28-29 tok/s each (41-43 before this release: the copy round's graphs reserve 256 MiB more
VRAM, 112 expert frames fewer when both contexts are full).

## Verified

- `ninfer_qwen4_exp_engine_real_test --ngram-exact` on a two-lane Engine: ids identical with a 7- and a
  15-token copy window, copies accepted.
- `ninfer_qwen4_exp_lanes_real_test --exact --cache --mtp 2` with copies on (cold ramp off): passes.
- On the deployed server: every reply correct at 1 and 2 sessions from 2K to 500K tokens, the edit case exact.

## Known limits

As 0.24.0-v100-qwen4.1. The NVMe context tier writes a prompt's checkpoint before the first token (8 s at
260K, 16 s at 500K); only the Host tier defers it.
