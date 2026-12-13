# NInfer 0.24.0-v100-qwen4.3 (Tesla V100, Qwen4-35B-A3B)

Three fixes to how the server keeps conversation checkpoints, for the same card and model; one binary
target (`ninfer-serve`, `sm_70`). No figure up to 121K tokens and no decode figure changes.

## What changed

- **A full checkpoint store no longer refuses new conversations.** The store values an unused one-off
  prompt by its length, and that value fades very slowly. Once long one-offs filled it, each turn of a new
  conversation was priced as one more, shorter one-off and refused, so every turn re-read the whole
  conversation. A prompt that extends an earlier request's prompt now counts as a conversation in use.
- **Separate questions after one document share it.** The end of the history before a final user message
  is a structural cache boundary of its own, saved by the first such question, so the next ones resume
  from it instead of each re-reading the document. It is not saved when it falls within 512 tokens of the
  point a request resumed from (a turn of one conversation), where it would cost more than it saves.
- **Long prompts no longer wait for their checkpoint to reach the disk.** A checkpoint larger than half of
  the RAM cache was written to the NVMe tier before the request finished: 8 to 77 s at 260K and 500K. Now
  its last pages, its partial page and its state go to the RAM frames that are free (leaving an eighth of
  them for the captures that follow), up to 4 GiB more drains to disk later from the GPU pages the request
  leaves, and only the rest is written at once. A question that arrives first copies the draining pages
  on the GPU. These extra writes wait until no request runs and pause while a checkpoint is read back,
  because prompts and answers read the n-gram table from the same disk; anything that needs them (a frame,
  GPU pages, a flush) still gets them at once. Every other checkpoint is written as before.

## Measured (the deployed `two-sessions` pod, 2026-12-12)

| | 0.24.0-v100-qwen4.2 | this release |
|---|---|---|
| 260K prompt, first token | 50.21 s (8.58 s of checkpoint) | 44.35 s (0.51 s) |
| 500K prompt, first token | 107.84 s (15.86 s of checkpoint) | 94.67 s (3.03 s) |
| three questions after a 260K document | 54 to 128 s each (full re-reads, full store) | 0.71 to 0.81 s each |
| full 4 GiB store: questions 2 to 10 after a 30K document | 4.13 to 4.17 s | 0.19 to 0.36 s |
| full 4 GiB store: turns 2 to 10 of a 30K conversation | 4.26 to 4.91 s | 0.16 to 0.20 s |

Every other benchmark was re-run against the previous release on the same server and disk and agrees
within run-to-run noise: prompts from 2K to 121K, the warm turn, the decode cases and the 24-prompt decode
set, two requests at once and decode by context length. BENCHMARKS.md, section 11, has the tables.

## Verified

- `ninfer_qwen4_exp_nvme_tier_test`: background drains (a restore, a host read and a later capture of a
  draining slab are ordered after it; a failed drain makes its slabs unreadable until rewritten; a tier
  destroyed with drains queued does not hang), frames taken at once, and held writes.
- `ninfer_qwen4_exp_context_cache_test`, `ninfer_qwen4_exp_memory_plan_test` (the drain's bounce buffer in
  the RAM ledger), `ninfer_qwen3_5_frontend_test` (the history boundary: shared by two questions, absent
  for a lone message, no change to the tokens) and the host-only context-cache tests, including the new
  `ninfer_resource_manager_test` case for a full store.
- Greedy answers resumed from checkpoints that were drained, partly drained or copied from draining GPU
  pages match those resumed from checkpoints kept in RAM, token for token (a 60K document and four
  questions, with 512 MiB and 1 GiB of RAM frames).

## Known limits

- A document and its question sent in one message share no checkpoint with the next question about that
  document unless the client marks the end of the document as a cache breakpoint.
- Under continuous load, the part of a 250K+ prompt's checkpoint still waiting is written when its space
  is needed, and that request waits for it, as every long prompt did before.
- Seen in both releases, not changed by this one: a third 500K prompt in a row decodes its answer at
  about 41 tok/s.
- Two long prompts sent together are prefilled in turn: the second waits for the first's current call
  (about 2 s at 30K), and both reach their first tokens in the time of two prompts.
