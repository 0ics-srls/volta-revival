# NInfer 0.24.0-v100-qwen4.1 (Tesla V100, Qwen4-35B-A3B)

A release for a Tesla V100-PCIe-32GB serving
Qwen4-35B-A3B (Q6_K experts, MTP drafter). It is not a NInfer-3090 `-rtx3090` release, and it ships one
binary target (`ninfer-serve`, `sm_70`).

Base: 0.24.0-rtx3090 plus the Volta work up to v54 (the build measured as the baseline below).

## What changed since v54

Cold prompt processing, 30.6K tokens: **5.471 s -> 4.08 s (5,602 -> 7,510 tok/s, -25%)**. Decode is
unchanged. The steps are in `docs/maintainer/volta-port.md`, one entry a version (v55-v76):

- Expert MoE: role-split fused Q6_K kernels (v55-v57, v61, v65).
- Query-sparse attention: the quad kernel (v58), its page lookups (v65), selection (v67, v68), the
  tile arithmetic (v70).
- Gated delta net: helper warps and register-held inverses (v66), loads requested ahead (v69).
- Hyper-connections: the inject and the gate rows inside the mix's stats launch, a shorter exact BF16
  rounding (v71), 8,192-column `W_up` slices (v73).
- Call structure: 72 KiB of workspace a token (v63, v64), the cold n-gram ramp (v59, v60), the n-gram
  table in RAM and in unused expert RAM slots (v62), the drafter's cells four times wider (v71), the
  context capture's KV pages copied after the first token (v72).

## Fixes in this release

- **Repeatable output (v75).** The quad attention kernel built its union of blocks by racing threads,
  so about 1% of its outputs moved by a BF16 step between runs and greedy output was not repeatable.
  The union now has a fixed order, bit for bit the fixed-order reference, at the same speed.
- **Deferred capture pages are safe on every path (v74).** They hold their own slab references, only a
  capture inside a prefilling prompt defers, and a copy that cannot be made turns prefix reuse off
  instead of leaving a checkpoint with unwritten pages.
- **Eight lanes start (v76).** `--max-concurrency 8` with `--partial-ram-residency` failed to start
  (on v54 as well): the early VRAM sizing left out each lane's checkpoint staging buffer.

## Measured (dev V100, the release binary's source, 2026-12-11)

Single session, 1 lane x 524,288 tokens, MTP 7, n-gram table in RAM (`--ngram-ram-mib auto`):

| prompt tokens | time to first token | prompt processing |
|---|---|---|
| 2.1K | 0.40-0.46 s | 4,600-5,300 tok/s |
| 8.0K | 1.23 s | 6,530 tok/s |
| 15.8K | 2.09-2.18 s | 7,220-7,540 tok/s |
| 30.6K | 4.08 s | 7,510 tok/s |
| 60.0K | 8.37-8.39 s | 7,140 tok/s |
| 121.7K | 18.0 s | 6,750 tok/s |
| 260.1K | 41.6 s | 6,260 tok/s |
| 499.8K | 91.5 s | 5,460 tok/s |

Decode (tok/s): math 244, edit 568-570 (exact), code 205, story 138. A warm turn of 3,880 new tokens
on a 30.9K cached prefix: 0.79 s to the first token.

Eight lanes x 65,536 tokens (no n-gram copy drafts, which need one lane): 108 / 101 / 130 / 153 tok/s
in all at 1 / 2 / 4 / 8 streams of a 4K prompt; a single session there decodes at 237 (math), 339
(edit), 204 (code), 132 (story) and processes 30.6K tokens in 5.14 s.

## Verified

- Unit suites on the V100: hyper-connection (also with the inject and the gate rows switched off),
  QSA, offloaded MoE, context cache, NVMe tier.
- Real-model Engine tests in the shipped configuration: `ninfer_qwen4_exp_engine_real_test --cache`
  (plain, `--mtp 7`, `--evict --host-mib 512`, and with `NINFER_CAPTURE_PAGES_AFTER=0`),
  `ninfer_qwen4_exp_mtp_real_test`, `ninfer_qwen4_exp_lanes_real_test --exact --cache --mtp 2` (with
  `NINFER_NGRAM_COLD_RAMP=0`, see below).
- Correct replies at every length from 2K to 512K, the edit case exact, warm turns and four and eight
  concurrent conversations resuming from their checkpoints.
- `STACK: 0` on every kernel this work changed; the changed sources also compile for `sm_86`.
- A code review of v70-v73; its findings are fixed in v74.

## Known limits

- **Output depends on a prompt's call structure.** A prompt processed as one wide call and the same
  prompt as several calls (the cold n-gram ramp's 1,024 + 3,072 + 4,096, or calls interleaved with
  other sessions) can give different greedy text: rounding, not a wrong result. With
  `NINFER_NGRAM_COLD_RAMP=0` the two-lane exactness test passes; with the ramp on, only its 8,192-token
  prompt differs. Concurrent sessions therefore need not reproduce a session run alone.
- **Lanes against context on a 64 GiB host beside another model server:** 1 x 524,288, 2 x 524,288,
  4 x 262,144 or 8 x 65,536 tokens start; 4 x 524,288 and 8 x 262,144 need 25 GiB of pinned RAM slots.
- **Images are not served with `--partial-ram-residency`** (the engine refuses the combination), and
  without it the model does not fit this host's free RAM: the vision path was not exercised.
- `NINFER_SM70_QSA_QUAD=0` selects the older pair kernel, which still has the racing union.
- On a host that swaps, a server started outside a no-swap cgroup can have its n-gram RAM table
  swapped out and take seconds longer on its first prompts (`docs/maintainer/volta-port.md`). A
  Kubernetes pod is not affected.
