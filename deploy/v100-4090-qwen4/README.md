# Qwen4-35B-A3B on a Tesla V100 32 GB and an RTX 4090 together

`serve.sh <A|B> [profile]` starts one `ninfer-serve` that uses both cards for the same model. The primary card runs
the model; the peer card holds the experts the primary has no room for and computes them through
`libninfer_peer_experts.so`, built for the peer's own architecture.

| arrangement | primary (binary `ninfer-serve`) | peer (library) |
|---|---|---|
| `A` | V100, build `sm_70` | RTX 4090, build `sm_89` |
| `B` | RTX 4090, build `sm_89` | V100, build `sm_70` |

| profile | sessions × context | n-gram copy drafts |
|---|---|---|
| `two-sessions` (default) | 2 × 524,288 | yes |
| `one-session` | 1 × 524,288 | yes |
| `three-sessions` | 3 × 524,288 | no |
| `four-sessions` | 4 × 524,288 | no |
| `four-short` | 4 × 262,144 | no |

Variables:

| variable | meaning |
|---|---|
| `NINFER_MODEL`, `NINFER_NGRAM_VOLUME` | the converted model and its n-gram table (required) |
| `NINFER_SERVER` | `ninfer-serve` built for the primary (required) |
| `NINFER_PEER_LIBRARY` | `libninfer_peer_experts.so` built for the peer (required) |
| `NINFER_PEER_DECODE` | `1`: plain decoding rounds also send their misses to the peer |
| `NINFER_PEER_PCIE_DIVISOR` | passed on to the server as given |
| `NINFER_NGRAM_ADVISE` | serve.sh sets `1` (`0` turns it off; measured at 469k: PLE on a fresh answer 0.43 -> 0.075 ms a round, writing within noise). With `NINFER_NGRAM_MAPPED=1`: each decode round asks the kernel to read ahead the pages of its verification rows as soon as the tokens they hash are known (the anchor's while the drafter runs, each draft's after its step), so the round's PLE copies them from the page cache instead of faulting them in from the drive; the same results |
| `NINFER_PEER_NARROW_FIT`, `NINFER_PEER_GATHER_ONCE` | read by the peer library when it opens; serve.sh sets `NINFER_PEER_NARROW_FIT=1` (`0` turns it off), `NINFER_PEER_GATHER_ONCE` is passed on as given (`1`; `NINFER_PEER_FUSED_INPUT` leaves the gather out): the narrow kernels' column template follows a call's widest expert instead of all its entries, and each column of a call's x crosses the link once instead of once per expert that reads it. The same results bit for bit. On the V100, 8 experts x 4 columns (a decode round's call at 469k): 128.0 us of the peer's stream with neither, 118.4 with the first, 101.9 with both (floor: 29.7 us, the records' bytes at 900 GB/s). `NINFER_PEER_NARROW_REGISTERS=1` (the register gate/up kernel) measured no better |
| `NINFER_PEER_FUSED_INPUT` | serve.sh sets `1` (`0` turns it off; measured on the server at 469k with `NINFER_PEER_NARROW_FIT=1`, ~269k calls: the V100's leg 115.9 -> 106.8 us a call, its stream 89.7 -> 77.5 us, writing on 24 varied prompts 193 -> 206 t/s; at 30k 229 -> 230), read by the peer library when it opens: a narrow call's input in one launch, each x column read once from the primary's mapped memory and cast to A8 straight into the entries' planes (the narrow route's own cast), and only the control words the kernels read copied, instead of the control block's copy, the gather and the precast. The same results bit for bit. On the V100, over 400 calls drawn from the server's shapes at 469k (6.8 experts of 1.6 columns a call): 78.0 us of the peer's stream with `NINFER_PEER_NARROW_FIT` alone, 68.7 with this too; the library's host time 14.8 -> 11.6 us |
| `NINFER_PEER_EVICT_HELD` | `1`: when the peer's cache must make room, it evicts first (among its least recently used records) the ones the primary holds, which decode and verification never ask the peer for, instead of the least recently used; the same results, only where the records sit changes |
| `NINFER_PEER_PREFILL` | `1`: in wide prompt calls the peer computes the experts the primary does not hold, from its own memory, beside the primary's own; the primary streams none of them from RAM. Not bit for bit the run without it (the peer's sums arrive rounded to BF16; the V100's from its FP16 tensor-core kernels) |
| `NINFER_PEER_PREFILL_SHARE` | with `NINFER_PEER_PREFILL=1`: `0`-`100` (default `100`), the percent of each layer's non-resident experts, the least used first, left to the peer; the others are streamed into the primary as without it |
| `NINFER_PEER_PREFILL_PIECE` | with `NINFER_PEER_PREFILL=1`: the tokens the peer computes at a time, a multiple of 64 from 64 to 16384 (default 4096); smaller pieces overlap more of the copies between the cards with its work |
| `NINFER_PEER_Q8_RS` | with `NINFER_PEER_PREFILL=1`: `0` keeps a V100 peer's Q8_0 experts on the block kernels instead of the role-split ones (the default; on Swift Q8 the peer's experts took 46% less time) |
| `NINFER_PEER_PREFILL_RESIDENT` | with `NINFER_PEER_PREFILL=1`: `0`-`100` (default `0`), the percent of each wide call's work on experts the primary holds that the peer takes as well: whole experts, the most-used in the call first; at `100` the primary computes no routed expert of a wide call. The peer loads those records too (from RAM, or from the primary's VRAM for experts that live only there): with Swift Q8 the V100's cache cannot hold all 10,240 experts, so high values make it reload records every call |
| `NINFER_PEER_PREFILL_INTERLEAVE` | with `NINFER_PEER_PREFILL=1`: `1` runs each wide call in two halves of its tokens whose layers alternate, so the primary computes one half's attention and experts while the peer computes the other half's experts, instead of each card waiting for the other inside a layer; `2` runs the same halves one after the other in each layer (the same results bit for bit, without the overlap: what the halves cost alone); `0` (default) runs the calls whole. Both halves' workspaces are held at once (about a whole call's), and the peer service keeps a second pinned buffer of sums |
| `NINFER_SM89_WIDE_TC` | `1`: the RTX 4090's wide prompt calls compute the experts of Q8_0 records (Swift Q8) on int8 tensor cores (calls of 64 tokens or more, every expert with more than 8 of the call's tokens) instead of the dp4a kernels; the same results bit for bit (the canonical arithmetic, step by step). Decode and verification rounds are unchanged; the peer library on a 4090 (arrangement `A`) takes it too |
| `NINFER_DECODE_PROMOTION_INTERVAL` | the tokens between two decode promotions of a layer into the primary's expert cache, `0`-`1024`; serve.sh sets `64` (the server alone picks 8 on this link). The peer computes the misses, and fewer promotions leave the primary's link to them: with 24 varied prompts, writing at 30k / 469k tokens, 8 gave 207 / 177 t/s, 32 gave 229 / 200 and 227 / 192, 64 gave 233 / 203, 128 gave 233 / 199 (32-128 within run-to-run noise); the edited-file prompt at 469k went from 370 to 461 t/s between 8 and 64. `0` stops promotions once the cache has filled, and long answers then stop following their topic |
| `NINFER_DECODE_STAGES` | `1`: every decode or verification round of one sequence, the MTP drafter's calls and the sampling mark their stages with a one-thread kernel that reads the GPU's timer (it runs inside the captured graphs too), and each request line adds a `decode clock` clause: rounds, tokens a round, milliseconds a round, and per round PLE, mix, attention, GDN, routing, experts, shared expert, the wait for the CPU's or peer's misses, combine, head, then sampling (plain rounds) or acceptance (verification rounds), the commit (from the acceptance to the drafter's catch-up: the host's wait and decision, and the commit's kernels), the drafter's cells (its catch-up), the wait before each draft step (the host's work between the drafter's calls: the expert cache's round update, the n-gram reads, the staged drafts' syncs), each draft step's attention, experts and head, and the time between rounds; then the total, the expert cache's misses a round, and the drafter's cell calls and draft steps a round. Each stage is the time up to its mark on the GPU, so host time that leaves the GPU idle lands in the stage whose mark comes next. The results are unchanged. Without it too, a `decode misses` line before each request line tells who computed the misses (the CPU or the peer, or this GPU from RAM), the records the peer loaded for them and the time it took, and the promotions: how many wrote a victim back to RAM first, were used since, or were evicted unused |
| `NINFER_PEER_PREFILL_ROUTED` | with `NINFER_PEER_PREFILL=1`: `0` has the peer load each piece's expert records once the piece arrives, on its compute stream, instead of loading the whole call's records ahead from its routing on a stream of their own (`1`, the default); the same results, to compare the two |
| `NINFER_HOST`, `NINFER_PORT`, `NINFER_API_KEY`, `NINFER_ALLOWED_HOST`, `NINFER_CONTEXT_DIR`, `NINFER_CPU_WORKERS`, `NINFER_ALLOW_SWAP` | as in `deploy/v100-qwen4/serve.sh` |

The cards are found by name, exactly one of each, and both must have under 600 MiB in use. The `NINFER_SM70_*`
switches are set only in arrangement `A`, where the primary is the V100.
