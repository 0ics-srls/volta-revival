# NInfer 0.24.0-v100-qwen4.5 (Tesla V100, Qwen4-35B-A3B)

One change to when the server writes long prompts' checkpoints to disk; same card, model and flags.

## What changed

- **Checkpoint pages are written to disk while answers are decoded.** A checkpoint larger than half of the
  RAM cache keeps up to 4 GiB of its pages on the GPU until they are written to the NVMe tier. Those writes
  used to wait until no request ran at all, so under steady traffic they took 19 to 146 s, and a long
  request arriving meanwhile ran with about 1,500 fewer experts in VRAM. They now run beside decoding and
  wait only while a prompt is being read (prefill), where they would compete with its n-gram reads. They
  finish in 3 to 7 s. `NINFER_NVME_WRITE_GATE=idle` restores the old behaviour, `never` lets them run during
  prefill too.

## Measured (two sessions, 524,288-token context, images on, 2026-12-13)

Six servers on the same card and disk, two of each mode, in the order idle, prefill, never, never,
prefill, idle.

| | before (`idle`), two runs | this release (`prefill`), two runs |
|---|---|---|
| prompt 8K / 30K / 121K / 500K | 1.22-1.24 / 4.53-4.54 / 18.35-18.39 / 92.1-92.4 s | 1.23-1.26 / 4.54 / 18.38-18.42 / 92.5-92.6 s |
| decode math / edit / code / story, tok/s | 192 / 570 / 204 / 129-130 | 192 / 570 / 204 / 130 |
| 24-prompt decode set, mean tok/s | 196.1 / 194.9 | 199.8 / 199.9 |
| warm turn on a 30K conversation | 1.21 / 1.39 s | 0.91 / 0.87 s |
| a 30K prompt right after long ones | 6.2-6.3 s | 4.2-4.3 s |
| a 121K prompt right after long ones | 20.7-20.8 s | 18.2 s |
| two 30K prompts at once, decode each | 35 and 65-66 tok/s | 80 and 80 tok/s |
| two 121K prompts at once | 39.8-42.0 s, 54-69 tok/s each | 38.5-38.7 s, 70-75 tok/s each |
| decode with a 500K-token context | 58 / 84 tok/s | 101 / 101 tok/s |

`never` measured like `prefill` except one warm turn (1.78 s), as writes ran beside its prefill.

Data: `docs/benchmarks/v100-qwen4/data/qwen4.5/`.
