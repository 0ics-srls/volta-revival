# volta-revival

**Qwen4-35B-A3B on one Tesla V100.** This inference server runs **Qwen4-35B-A3B** with a **524,288-token context** on a single Tesla
V100 32 GB. It processes a 30,000-token prompt in about 4.5 seconds and generates 130 to 280
tokens a second, depending on the text. It also reads images and video, at no cost to text speed.

This repository is the Qwen4 line of [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast).
That project forked [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) to serve
Qwen3.8-27B. This Qwen4 engine uses a different base: it extends the V100 port and Qwen4 support
from [NInfer-3090](https://github.com/ashalliants/ninfer-3090). Both lines trace back to
[Neroued/ninfer](https://github.com/Neroued/ninfer).

Version `0.24.0-v100-qwen4.5`. [Benchmarks](BENCHMARKS.md) ·
[Setup guide for an LLM agent](LLM_SETUP.md) · [What made it fast](INNOVATIONS.md) ·
[Engineering notes](docs/maintainer/volta-port.md) ·
[Release notes](docs/release-notes/RELEASE_NOTES_0.24.0-v100-qwen4.5.md)

## Benchmarks

All figures below were measured on 2026-12-11 on one Tesla V100-PCIe-32GB over the HTTP API (the
260K and 500K first-token figures on 2026-12-12, with release `0.24.0-v100-qwen4.3`),
using the recommended model file (Unsloth's UD-Q6_K_XL) and the `two-sessions` profile. The card
runs with ECC off and its memory clock raised from the stock 877 MHz to 1,053 MHz; a stock card
was not measured. Method, hardware and raw data are in [BENCHMARKS.md](BENCHMARKS.md).

### Prompt processing and decoding by context length

One request at a time. The first three columns measure a cold prompt of that length with no cached prefix. The
decode columns report tokens per second for each workload sent as the next turn after a document of that length,
so generation attends over the full context. Values are means: 24 varied prompts and two answers per case up to
121K; 8 varied prompts and one answer per case at 260K and 500K.

| Context | Time to first token | Prompt speed (tok/s) | Decode: 24 varied prompts | Edited file | Code | Math | Story |
|---|---|---|---|---|---|---|---|
| 2K | 0.47 s | 4,576 | 188 | 554 | 240 | 195 | 128 |
| 8K | 1.33 s | 6,026 | 187 | 554 | 204 | 192 | 134 |
| 30K | 4.53 s | 6,761 | 183 | 545 | 210 | 186 | 124 |
| 60K | 8.51 s | 7,047 | 182 | 528 | 206 | 172 | 123 |
| 121K | 18.4 s | 6,618 | 125 | 486 | 122 | 118 | 98 |
| 260K | 44.4 s | 5,864 | 109 | 366 | 133 | 127 | 92 |
| 500K | 94.7 s | 5,280 | 90 | 240 | 100 | 107 | 78 |

Decode stays flat up to 60K and then drops for two reasons. Attention searches more history each step, and above
about 60K the attention cache reclaims VRAM from expert slots: about 900 of 10,239 at 121K and 2,100 at 500K,
where up to 4% of expert lookups miss VRAM. The edited file remains exact at every length. Because 260K and 500K
use a single answer per case, a few percent difference from a neighbouring row (such as code at 121K and 260K) is
within measurement spread.

Short prompts vary most across runs: 2K ranged from 0.47 to 0.80 s in BENCHMARKS.md. At 260K and 500K the
release before this one also wrote the conversation checkpoint to disk before the first token (50.2 s and
107.8 s); now 0.5 s and 3.0 s of checkpoint remain, and model compute takes 43.3 s and 91.0 s. On the test
harness without disk checkpoints, the fastest 30K run reached 4.08 s (7,510 tok/s).

### Decoding

| Workload | Tokens per second |
|---|---|
| 24 varied prompts, greedy, 256 tokens each | 199 mean (145 to 280) |
| Returning an edited 98-line file, greedy | 571 |
| Writing a Python package, temperature 0.6 | 204 |
| Math derivation with thinking, greedy | 164 to 192 |
| Story, temperature 0.6 | 129 |

Throughput depends mainly on how many tokens the built-in drafter predicts correctly, so it varies
by prompt more than by anything else. Copied text is the fastest case because the server verifies
up to 15 tokens per step. A follow-up turn in a cached 30K-token conversation (3,880 new tokens)
responds in 0.84 s.

### Two concurrent requests

Two distinct prompts sent simultaneously. One prompt already keeps the GPU busy, so prompt
processing throughput is shared rather than additive.

| Prompt, each | First token, both | Prompt speed, both | Decode, each |
|---|---|---|---|
| 2K | 0.8 s | 5,029 tok/s | 80 tok/s |
| 30K | 9.2 s | 6,672 tok/s | 77 tok/s |
| 121K | 38.8 s | 6,281 tok/s | 62 tok/s |
| 500K | 291 s | 3,433 tok/s | 27 tok/s |

Two full 500K contexts are the worst case. Their attention cache takes VRAM from the experts and
RAM from the n-gram table, forcing most n-gram reads onto disk. That row ranged from 240 to 407 s
across three runs.

### Profiles compared

Single-request time to first token and decode speed on the edited-file case. These runs used the
earlier re-encoded model file, which matches the recommended file in speed (see below).

| Profile | Context each | 30K prompt | 121K prompt | Edited file |
|---|---|---|---|---|
| `one-session` | 524,288 | 4.17 to 4.61 s | 18.2 s | 568 tok/s |
| `two-sessions` | 524,288 | 4.54 s | 18.4 s | 570 tok/s |
| `four-sessions` | 262,144 | 4.32 s | 18.4 s | 346 tok/s |
| `eight-sessions` | 65,536 | 5.15 s | does not fit | 339 tok/s |

### Model file

The experts must be 6-bit for all of them to fit on the card. Two ways to produce them were
compared in llama.cpp against the Q8_0 model on wikitext-2 (40 chunks of 1,024 tokens):

| Model file | Mean KL divergence | Same top token | Perplexity | Decode, 24 prompts |
|---|---|---|---|---|
| Unsloth UD-Q6_K_XL, converted directly (recommended) | 0.0210 | 94.15% | 6.405 | 201 tok/s |
| Q8_0 with its experts re-encoded to Q6_K | 0.0203 | 94.12% | 6.425 | 198 tok/s |
| Unsloth UD-Q4_K_M, for scale | 0.0350 | 92.31% | 6.433 | not served |

Mean KL divergences differ by 4%, about one and a half standard errors, while perplexities lean
the other way; in practice the two files are equal. Because the reference is the Q8_0 parent of
the re-encoded file, the comparison favours that file if anything. Unsloth's file is quantised
once from the original weights and comes from a published download, so it is recommended.

### What has been measured, and what has not

Measured on the deployed setup (Unsloth UD-Q6_K_XL, `two-sessions` profile, the server as it runs in production):

| Benchmark | Lengths or cases | Headline |
|---|---|---|
| Cold prompts, one request | 2K, 8K, 30K, 60K, 121K, 260K, 500K | 30K in 4.53 s; peak 7,047 tok/s at 60K; 500K in 94.7 s |
| Decode, 24 varied prompts | short context | 199 tok/s mean, 145 to 280 |
| Decode, single cases | edited file, code, math, story | 571 (exact), 204, 164 to 192, 129 tok/s |
| Decode by context length | all five workloads, 2K to 500K | varied prompts 188 at 2K, 182 at 60K, 125 at 121K, 90 at 500K |
| Two requests at once | 2K, 30K, 121K, 500K | 30K: both first tokens at 9.2 s, then 77 tok/s each |
| Model file comparison | KL divergence, decode set, long prompts | Unsloth and re-encoded Q6 equal in quality and speed |

Measured with the earlier re-encoded Q6 file, which runs at the same speed:

- the `one-session`, `four-sessions` and `eight-sessions` profiles;
- the best clean run (30K in 4.08 s, 7,510 tok/s) on the test harness, without the disk checkpoint tier.

Not measured, or measured thinly:

- **Very long contexts.** Decode by context length at 260K and 500K rests on 8 varied prompts and one answer per
  case, because more answers would have filled the checkpoint store.
- **Real traffic.** All figures come from synthetic prompts. The server has not yet served real users, and the
  replay of recorded agent sessions in `tools/bench/agent_replay` has not been run against it.
- **Drafting with two requests at once.** When two requests decode together, speculative drafting stops, which is
  why each gets about 77 tok/s. The option meant to keep it on (`--mtp-rows-verify`) has not been tested here.
- **A stock card.** Every figure was taken with ECC off and the memory clock at 1,053 MHz.
- **Other hosts.** One machine only; a slower PCIe link, less RAM or a slower disk will change the long-prompt
  figures most.

Problems the benchmarks found, all fixed in `0.24.0-v100-qwen4.3`:

- **A full checkpoint store refused new conversations.** The store values an unused one-off prompt by its length,
  and that value fades very slowly. Once long one-offs filled it, each turn of a new conversation saved its
  checkpoint at a position nobody had asked for before, was priced as one more, shorter one-off and refused, so
  every turn re-read the whole conversation until a restart. A prompt that extends an earlier request's prompt now
  counts as a conversation in use. Reproduced on a 4 GiB store filled with six 60K-token one-offs: turns 2 to 10
  of a new 30K conversation went from 4.3 to 4.9 s to the first token (each a full re-read) to 0.16 to 0.20 s.
- **Separate questions about one document each re-read it.** Each question ended its prompt past the document, so
  none could resume where another left off, and once a full store had refused the document's own checkpoint every
  question re-read the whole document (54 to 128 s each at 260K in the decode-by-context benchmark). The end of the
  history before a final user message is now a shared boundary of its own, saved by the first such question.
  Reproduced on the same full store: questions 2 to 10 after a 30K document went from 4.1 to 4.2 s each to 0.19
  to 0.36 s. A document and its question sent in one message still share nothing; mark the document with a cache
  breakpoint (`cache_control`, or `prompt_cache_breakpoint` on the OpenAI API).
- **Long prompts waited for their checkpoint to reach the disk.** A checkpoint larger than half of the 4 GiB RAM
  cache was written to disk before the request could finish, which held every request for 8 to 77 s at 260K and
  500K. Such a checkpoint now goes to free RAM, and up to 4 GiB more is written to disk in the background from the
  GPU pages the request leaves; only what neither takes is written at once. These extra writes wait until no
  request is running, because prompts and answers read the n-gram table from the same disk; a question that
  arrives first copies the rest from those GPU pages. On the deployed server a 260K prompt now takes 44.4 s to
  the first token (was 50.2 s) and a 500K prompt 94.7 s (was 107.8 s).

These fixes change no figure up to 121K or any decode figure: re-measured on the same disk, the released and the
fixed build agree within run-to-run noise ([BENCHMARKS.md](BENCHMARKS.md), section 11). The checkpoint changes
alter where checkpoint bytes are stored, never their values: answers resumed from them match, token for token.

## Getting started

Requirements: a V100 with 32 GB, CUDA 12.8 or 12.9 (CUDA 13 no longer compiles for this card),
about 64 GB of RAM, Linux, Python 3.11 or newer, and about 130 GB free on an NVMe drive (64 GB
more if you enable the disk checkpoint tier).

RAM: the server itself needs about 27 GiB with the `two-sessions` profile (18.3 GiB of expert slots, which also
hold most of the n-gram table, 4 GiB of conversation checkpoints, 3 GiB of buffers and margins). A machine that
runs nothing else needs at least 32 GB; 64 GB was the tested size, shared with a second model server. The
`one-session` profile needs about 6 GiB less. Sizes other than the tested one were not tried.

```bash
git clone https://github.com/ddominet/volta-revival.git && cd volta-revival

# 1. Build the server (an hour the first time on 16 cores)
scripts/v100_build.sh ninfer-serve

# 2. Download Unsloth's UD-Q6_K_XL GGUF (two files, 52 GB)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/gguf

# 3. Convert it to the server's format (CPU only, about 7 minutes; needs torch, numpy, safetensors)
python3 -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu \
    --model models/gguf/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
    --out models/qwen4_35b_a3b_ud_q6_k_xl.ninfer \
    --ngram-out models/qwen4_35b_a3b_ud_q6_k_xl.ngram

# 3b. Optional, for images and video: add Unsloth's vision tower (0.9 GB, about 3 minutes)
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models/gguf
python3 -m tools.convert.add_mmproj models/qwen4_35b_a3b_ud_q6_k_xl.ninfer models/gguf/mmproj-BF16.gguf \
    models/qwen4_35b_a3b_ud_q6_k_xl_vision.ninfer

# 4. Serve it (for images: the _vision.ninfer file and NINFER_VISION=1)
NINFER_MODEL=models/qwen4_35b_a3b_ud_q6_k_xl.ninfer \
NINFER_NGRAM_VOLUME=models/qwen4_35b_a3b_ud_q6_k_xl.ngram \
deploy/v100-qwen4/serve.sh two-sessions

# 5. Check and measure it
curl -s http://127.0.0.1:8080/health
tools/v100/qwen4_bench.py single results/one-request.jsonl
```

Conversion repacks the GGUF into the server's format without altering any weight: experts are
grouped into one record per expert, and the 20 GB n-gram embedding table is written to a separate
file. You can delete the GGUF files afterwards.

The server exposes the OpenAI and Anthropic HTTP APIs ([docs/serving.md](docs/serving.md)).
[LLM_SETUP.md](LLM_SETUP.md) covers these steps with verification checks and systemd or Kubernetes
deployment; it is written so a coding agent can follow it unattended.

Put the checkpoint folder (`NINFER_CONTEXT_DIR`) on an NVMe drive and run TRIM on that drive every hour
(a systemd timer; [deploy/v100-qwen4/README.md](deploy/v100-qwen4/README.md#deploying-qwen4-35b-a3b-on-a-tesla-v100)
shows it). The server creates and deletes a 64 GiB file at every start, and a drive that is not told
the space is free, a QLC drive above all, gets much slower.

### Profiles

All profiles use the same binary and model file; they differ only in how the 32 GB are partitioned.

| Profile | Sessions x context | Use it for |
|---|---|---|
| `two-sessions` | 2 x 524,288 | the default: long contexts, and a second request does not wait |
| `one-session` | 1 x 524,288 | strictly one request at a time |
| `four-sessions` | 4 x 262,144 | a few agents working in parallel |
| `eight-sessions` | 8 x 65,536 | many short conversations |

## What is new

NInfer-3090 already ran Qwen4-35B-A3B on a V100 at about 930 to 1,340 tok/s for prompts and 104 to
163 tok/s for decoding on its maintainers' machine (Q8_0 experts, a different host). This release
is about making it fast on that card. The summary below has the main points; [INNOVATIONS.md](INNOVATIONS.md)
lists every change with its measured effect.

**All experts in VRAM**
- Every routed expert (10,239 of 10,240) stays in VRAM alongside a 524,288-token context. At Q8_0
  only about 80% fit.
- The attention cache starts at 420 MiB and reclaims memory from the experts only as a context
  grows.
- Resident experts are read in place, avoiding staging copies and cold misses on the first prompt.

**Volta tensor cores on every heavy kernel**
- The V100 provides FP16 tensor cores only, with no integer or BF16 tensor instructions.
- Expert layers decode 6-bit weights in registers and multiply on tensor cores, splitting decode
  and multiply across separate warps.
- Attention processes four queries at once from shared key/value blocks, keeping softmax in
  registers.
- Large dense products run through FP16 cuBLAS with overflow-safe scaling at 87 to 91 TFLOPS,
  against about 98 TFLOPS that cuBLAS reaches on this card.
- The hyper-connection mixer, gated delta net, router and convolution also use tensor-core or
  vectorised kernels.

**Larger prompt chunks**
- Prompts run in calls of up to 16,384 tokens at 72 KiB of workspace per token, so a 30K prompt
  takes two calls.
- The 20 GB n-gram table stays in RAM, in memory the experts are not using, and rows for the next
  call are read from disk while the current call runs.
- Conversation checkpoints held in RAM are copied after the first token instead of before.

**Faster decoding**
- Faster single-token Q6_K kernels.
- The server verifies up to 15 copied tokens per step instead of 7, which produces the 571 tok/s
  edited-file result.
- Copy drafting stays active on multi-session servers whenever a single request decodes alone;
  previously it turned off whenever more than one session was configured.

**Deterministic and verified**
- Output is repeatable across runs. Previously, one attention kernel assembled a set in thread
  completion order, shifting about 1% of its outputs by a rounding step.
- Speculative decoding is exact: the model verifies every drafted or copied token, and tests check
  output token for token against plain decoding.
- Two fast replacements for rounding and SiLU were verified against the originals over all 2^32
  32-bit inputs.

**Images and video**
- `--vision` now works on these profiles. An image is encoded in expert memory lent for a moment,
  after the experts that would be overwritten are copied to RAM, so the expert cache, prefill and
  decode stay as they were: within 0.4% at every prompt length from 8K to 500K tokens, and the same
  decode text and speed (BENCHMARKS.md, section 12).
- A new image takes 0.14 to 0.2 s to encode, a 1920 x 1080 one 0.6 s; 42 of 42 test questions about
  photos of text, a chart, an invoice, a video and several images at once were answered correctly.

**Serving fixes**
- A full checkpoint store no longer refuses a new conversation's checkpoints turn after turn; see
  [Problems the benchmarks found](#what-has-been-measured-and-what-has-not).
- Separate questions about one document, and a regenerated last message, resume from the shared history.
- Long prompts no longer wait for their checkpoint to reach the disk.
- Background checkpoint writes to NVMe now run while answers decode, pausing only during prompt
  prefill, so long checkpoints finish in 3 to 7 s instead of 19 to 146 s under steady traffic and
  free their GPU pages for the next long request ([BENCHMARKS.md](BENCHMARKS.md), section 13).
- An eight-session server now passes start-up checks and starts cleanly.
- Mid-prompt checkpoints can no longer be left partially written.

## Limits

- Images need the model file with the vision tower (31.7 GB instead of 30.8 GB) and 0.85 GiB more RAM. While
  images are being encoded, the other session's answer decodes about 10% slower for those seconds.
- Greedy output can differ slightly between a lone request and one run concurrently with another
  due to rounding; both outputs are valid.
- The checkpoint of a prompt of 250K tokens or more is written to disk between requests. Under continuous load the
  part that is still waiting is written when its space is needed, and that request then waits for it, as every
  long prompt did before.
- Two 500K contexts decoding simultaneously run at about 27 tok/s each.
- A long document and a question sent in one message cannot share a checkpoint with the next question about
  the same document unless the client marks the end of the document as a cache breakpoint.
- All measurements come from one host: a 16-core Ryzen 9 5950X, 64 GB of RAM shared with another
  model server, PCIe Gen3 x8 and an NVMe drive.

## Thanks

- [NInfer-3090](https://github.com/ashalliants/ninfer-3090) provides the engine: the V100 port
  this work started from, Qwen4 support, the context cache, copy drafting and the converter. Its
  README is kept as [README.ninfer-3090.md](README.ninfer-3090.md) and its contributors are listed
  in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- [Neroued/ninfer](https://github.com/Neroued/ninfer), the original NInfer repository.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), the V100 fork from which
  [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) originated.
- [Infernix](https://github.com/wallawalla47/infernix), source of the Qwen4 model code: forward
  pass, expert cache, elastic attention cache and drafter rules.
- [Unsloth](https://huggingface.co/unsloth) for the GGUF files.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the weight formats and quality
  measurements.
- [jajmangold](https://github.com/jajmangold), whose NInfer-3090 contribution showed that FP16
  cuBLAS serves a V100 much better than emulated integer instructions.

## Licence

Apache-2.0, matching NInfer-3090. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
