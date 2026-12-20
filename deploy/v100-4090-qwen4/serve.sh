#!/usr/bin/env bash
# serve.sh ARRANGEMENT [PROFILE]: start ninfer-serve for Qwen4-35B-A3B on a Tesla V100 32 GB and an RTX 4090
# working on the same model. One card runs the model (the primary); the other (the peer) holds experts the
# primary has no room for and computes them through the peer library of its own architecture. The server flags
# are those of deploy/v100-qwen4/serve.sh.
#
#   ARRANGEMENT   primary (binary)    peer (library)
#   A             V100 (sm_70)        RTX 4090 (sm_89)
#   B             RTX 4090 (sm_89)    V100 (sm_70)
#
#   PROFILE         sessions x context per session      n-gram copy drafts
#   two-sessions    2 x 524,288 tokens (default)        yes, while a request decodes alone
#   one-session     1 x 524,288 tokens                  yes
#   three-sessions  3 x 524,288 tokens                  no
#   four-sessions   4 x 524,288 tokens                  no
#   four-short      4 x 262,144 tokens                  no
#
# Required:
#   NINFER_MODEL          the converted model (see LLM_SETUP.md)
#   NINFER_NGRAM_VOLUME   its n-gram table
#   NINFER_SERVER         ninfer-serve built for the primary's architecture (70 for A, 89 for B)
#   NINFER_PEER_LIBRARY   libninfer_peer_experts.so built for the peer's architecture (89 for A, 70 for B)
# Optional:
#   NINFER_PEER_DECODE    1 = plain decoding rounds also send their misses to the peer; passed on as given
#   NINFER_PEER_PCIE_DIVISOR  passed on as given
#   NINFER_PEER_NARROW_FIT, NINFER_PEER_FUSED_INPUT  1 each (default; 0 turns it off): the peer library's narrow calls
#                         size the column template to a call's widest expert and take their input in one launch (each
#                         x column cast to A8 once, the control words copied by it); the same results
#   NINFER_QSA_PARALLEL_FILTER  1 (default; 0 turns it off): the sliced QSA selection filters in every slice CTA; the
#                         same results
#   NINFER_L2_PREFETCH_NEXT  2 (default; 1 joins after the combine instead, 0 turns it off): while a layer waits for
#                         the peer, the next layer's mixers and router are read into L2 on a side stream, joined at
#                         the next layer's fork (the RTX 4090 as primary only; the V100 ignores it); the same results
#   NINFER_PEER_GATHER_ONCE=1  without NINFER_PEER_FUSED_INPUT, each x column across the link once; passed on as given
#   NINFER_PEER_ARMED=1   the peer answers the narrow requests with its own kernels, queued ahead of each request (no
#                         host work between a request and its answer); the same results; passed on as given
#   NINFER_PEER_EVICT_HELD=1  the peer's cache makes room first with the records the primary holds (decode never asks
#                         the peer for them) instead of the least recently used; the same results; passed on as given
#   NINFER_PEER_PREFILL=1 wide prompt calls (NINFER_WIDE_CHUNK) hand the peer the experts the primary does not hold:
#                         the peer computes them from its own memory beside the primary's own, and the primary streams
#                         none of them from RAM; passed on as given
#   NINFER_PEER_PREFILL_SHARE  with it, 0-100 (default 100): the percent of each layer's non-resident experts, the
#                         least used first, left to the peer; the others are streamed into the primary as without it
#   NINFER_PEER_PREFILL_PIECE  with it, the tokens the peer computes at a time (a multiple of 64 from 64 to 16384,
#                         default 4096): smaller pieces overlap more of the copies between the cards with its work
#   NINFER_PEER_Q8_RS=0   with it, a V100 peer computes Q8_0 experts on the block kernels instead of the role-split
#                         ones (the default: measured 46% less time for the peer's experts); passed on as given
#   NINFER_PEER_PREFILL_RESIDENT  with it, 0-100 (default 0): the percent of each wide call's work on experts the
#                         primary holds that the peer takes as well (whole experts, the busiest first); the peer loads
#                         those records too, from RAM or from the primary's VRAM, within its cache
#   NINFER_PEER_PREFILL_INTERLEAVE  with it, 1 runs each wide call in two halves whose layers alternate, so the
#                         primary computes one half while the peer computes the other's experts; 2 runs the same
#                         halves one after the other (the same results, without the overlap); 0 (default) whole calls
#   NINFER_SM89_WIDE_TC=1 the RTX 4090's wide prompt calls compute Swift Q8's experts with int8 tensor cores instead of
#                         the dp4a kernels: the same results bit for bit; decode is unchanged; passed on as given
#   NINFER_DECODE_PROMOTION_INTERVAL  tokens between two decode promotions of a layer (0-1024, default 64 here; 0
#                         stops them once the cache has filled)
#   NINFER_DECODE_STAGES=1  each request line adds a "decode clock" clause: the decode rounds' stages on the GPU's
#                         clock, per round and in all (a timer kernel at each stage boundary: some cost per round)
#   NINFER_PEER_PREFILL_ROUTED=0  with it, the peer loads each piece's expert records once the piece arrives instead
#                         of loading the call's records ahead from its whole routing (default 1); to compare the two
#   NINFER_HOST           listen address (default 127.0.0.1); NINFER_PORT (default 8080)
#   NINFER_API_KEY        bearer key; required when NINFER_HOST is not a loopback address
#   NINFER_ALLOWED_HOST   an extra host name clients may use in the Host header
#   NINFER_CONTEXT_DIR    a folder on an NVMe drive for the context cache's disk tier (64 GiB)
#   NINFER_NGRAM_RAM_MIB  RAM for the n-gram table (default auto: all of it, 20 GiB, when it fits); a lower value
#                         leaves RAM to a second engine on the same host, the other rows are read from the drive
#   NINFER_NGRAM_MAPPED=1 the n-gram table is mapped and served from the page cache, with no RAM reserved for it
#                         (the server reads it; set NINFER_NGRAM_RAM_MIB=0 with it)
#   NINFER_NGRAM_ADVISE   1 (default) with it, each decode round asks the kernel to read its verification rows ahead as
#                         the drafts arrive (madvise), so the round copies them from the page cache; 0 turns it off
#   NINFER_NGRAM_ROW_CACHE=1  with it, decode and verification rows stay in the host row cache once copied (2^20
#                         rows, 72 MiB; NINFER_NGRAM_CACHE_BITS 16..28 sizes it), so a page the page cache dropped
#                         since (a prefill sweeps the table through it) is not read from the drive again; the same
#                         results; passed on as given
#   NINFER_NGRAM_WARM=1   with it, once the model is loaded the whole table is read into the page cache in the
#                         background (buffered sequential reads, ~50 s at the drive's 440 MB/s; nothing pinned); the
#                         request line reports how much of it is resident; passed on as given
#   NINFER_LEAN_RESERVES=1  the RAM slots of --partial-ram-residency sized from what was measured, not the worst case:
#                         the wide lend at 96 KiB a column plus 64 frames (measured peak 74 KiB), 5 spare slots a
#                         layer; and no n-gram row cache for a mapped table without NINFER_NGRAM_ROW_CACHE; the
#                         same results (a lend the slots cannot hold is refused: that prompt prefills through the
#                         static route); passed on as given
#   NINFER_HOST_CONTEXT_MIB  pinned RAM for conversation checkpoints (default 4096); a checkpoint of a
#                         470,000-token conversation is 5.6 GiB, so parked conversations of that size need more
#   NINFER_CPU_WORKERS    CPU threads of the server (default 16)
#   NINFER_ALLOW_SWAP=1   start even though the process could be swapped
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
usage="usage: serve.sh <A|B> [one-session|two-sessions|three-sessions|four-sessions|four-short]"
arrangement="${1:-}"
profile="${2:-two-sessions}"
case "$arrangement" in
  A) primary_name=V100 peer_name=4090 ;;
  B) primary_name=4090 peer_name=V100 ;;
  *) echo "$usage" >&2; exit 2 ;;
esac
case "$profile" in
  one-session)    lanes=1 context=524288 copies=1 ;;
  two-sessions)   lanes=2 context=524288 copies=1 ;;
  three-sessions) lanes=3 context=524288 copies=0 ;;
  four-sessions)  lanes=4 context=524288 copies=0 ;;
  four-short)     lanes=4 context=262144 copies=0 ;;
  *) echo "unknown profile '$profile'. $usage" >&2; exit 2 ;;
esac

server="${NINFER_SERVER:?set NINFER_SERVER to ninfer-serve built for the primary card}"
library="${NINFER_PEER_LIBRARY:?set NINFER_PEER_LIBRARY to libninfer_peer_experts.so built for the peer card}"
model="${NINFER_MODEL:?set NINFER_MODEL to the converted model file}"
ngram="${NINFER_NGRAM_VOLUME:?set NINFER_NGRAM_VOLUME to the n-gram table of the model}"
host="${NINFER_HOST:-127.0.0.1}"
port="${NINFER_PORT:-8080}"
for f in "$server" "$library" "$model" "$ngram"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

# The cards, by name: exactly one of each, with nothing on them. The server takes both.
card() {
  local found
  mapfile -t found < <(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' -v n="$1" '$2 ~ n {print $1}')
  [ "${#found[@]}" -eq 1 ] || { echo "found ${#found[@]} cards named '$1': the arrangement needs exactly one" >&2; exit 1; }
  local used
  used="$(nvidia-smi -i "${found[0]}" --query-gpu=memory.used --format=csv,noheader,nounits)"
  used="${used// /}"
  [ "$used" -le 600 ] || { echo "the $1 already has $used MiB in use: stop what runs on it first" >&2; exit 1; }
  echo "${found[0]}"
}
primary="$(card "$primary_name")"
peer="$(card "$peer_name")"
export CUDA_VISIBLE_DEVICES="$primary,$peer"

case "$host" in
  127.*|localhost|::1) ;;
  *) [ -n "${NINFER_API_KEY:-}" ] || { echo "NINFER_HOST=$host is reachable from other machines: set NINFER_API_KEY" >&2; exit 1; } ;;
esac

# Every kernel is loaded at startup. With CUDA's lazy loading, the first launch of a kernel on the primary loads its
# module under a lock of the CUDA runtime and waits for the kernel in flight, which waits for the peer, whose thread
# waits for that lock: the call ends only on the heartbeat timeout.
export CUDA_MODULE_LOADING=EAGER
export NINFER_PARTIAL_ELASTIC_KV=1               # the KV pool grows out of expert frames as a context fills
export NINFER_PARTIAL_WIDE_LEND=1                # wide prompt calls borrow expert frames for their workspace
export NINFER_WIDE_CHUNK=16384                   # a prompt is processed in calls of up to 16,384 tokens
# One decode promotion per layer every 64 tokens (the server's own default on this link is 8): the peer computes the
# misses, and fewer promotions leave the link to them. Measured 2026-12-16, 24 varied prompts, writing at 30k / 469k
# tokens: 8 -> 207 / 177 t/s, 32 -> 229 / 200 and 227 / 192, 64 -> 233 / 203, 128 -> 233 / 199.
export NINFER_DECODE_PROMOTION_INTERVAL="${NINFER_DECODE_PROMOTION_INTERVAL:-64}"
# With a mapped n-gram table, each round's verification rows are read ahead as its drafts arrive (PLE on a fresh
# answer at 469k: 0.43 -> 0.075 ms a round). NINFER_NGRAM_ADVISE=0 turns it off.
export NINFER_NGRAM_ADVISE="${NINFER_NGRAM_ADVISE:-1}"
# The peer library's narrow calls: the column template sized to a call's widest expert, and the input in one launch.
# Measured 2026-12-16 at 469k, ~269k calls: the V100's leg 115.9 -> 106.8 us a call, writing on 24 varied prompts
# 193 -> 206 t/s (30k: 229 -> 230). The same results; 0 turns either off.
export NINFER_PEER_NARROW_FIT="${NINFER_PEER_NARROW_FIT:-1}"
export NINFER_PEER_FUSED_INPUT="${NINFER_PEER_FUSED_INPUT:-1}"
# The sliced QSA selection's filter in every slice CTA instead of the last to arrive, the score kernel three CTAs an
# SM. Measured 2026-12-17 at 469k (run 20261217-0516): the round's attention 1.52 -> 1.33 ms, MTP attention 0.62 ->
# 0.57, writing on 24 varied prompts 203 -> 210 t/s (30k: 237). The same results bit for bit (the V100 as primary
# gains nothing); 0 turns it off.
export NINFER_QSA_PARALLEL_FILTER="${NINFER_QSA_PARALLEL_FILTER:-1}"
# While a layer waits for the peer, the next layer's mixers and router read into the RTX 4090's L2 on a low-priority
# stream, joined at the next layer's fork (the V100 as primary ignores it: its L2 is too small). Measured 2026-12-17
# at 469k on the 27 of 32 answers whose PLE was not stalled by the host: 13.13 ms a round (run 20261217-0516) ->
# 12.67 (1247, mode 2), 4.20 -> 4.09 ms a token, mix 1.24 -> 0.97. The same results bit for bit; 1 joins after the
# combine, 0 turns it off.
export NINFER_L2_PREFETCH_NEXT="${NINFER_L2_PREFETCH_NEXT:-2}"
export NINFER_QSA_SKIP_DENSE_HIST=1
if [ "$arrangement" = A ]; then
  # The sm_70 routes of deploy/v100-qwen4/serve.sh: the primary is the V100.
  export NINFER_SM70_QSA_INDEX_HMMA=1
  export NINFER_SM70_MOE_EXPERT_HMMA=1
  export NINFER_SM70_MOE_EXPERT_Q8_WIDE=1
  export NINFER_SM70_MOE_EXPERT_HMMA_CPU_PREFILL=1
  export NINFER_SM70_PROJECTION_HMMA=1
  export NINFER_SM70_GDN_CHUNKED=1
  export NINFER_SM70_TENSOR_CORES=1
fi

args=(
  "$model"
  --host "$host" --port "$port"
  --model-id qwen4-35b-a3b
  --config "$repo/scripts/profiles/qwen4-35b-a3b-tuned.json"
  --max-concurrency "$lanes"
  --max-context "$context" --kv-capacity "$context"
  --ngram-ram-mib "${NINFER_NGRAM_RAM_MIB:-auto}" --ngram-volume "$ngram"
  --partial-ram-residency --no-expert-state
  --host-context-mib "${NINFER_HOST_CONTEXT_MIB:-4096}"
  --allow-unlocked-host-memory
  --ram-headroom-mib 1024
  --hot-embedding-rows 8192
  --moe-fused-route
  --prefill-chunk 1024
)
# For measuring what the speed paths change in the output (the model's own distribution is the run without them):
# NINFER_SPEC=none decodes without MTP drafts, NINFER_NGRAM_COPIES=0 without the n-gram copy drafts, NINFER_HC_INT8=0
# reads the hyper-connection mixers in their own precision. Unset, the served arrangement.
[ "${NINFER_SPEC:-mtp}" = none ] \
  || args+=(--spec mtp --draft-tokens 7 --mtp-joint-acceptance --gdn-async-commit --mtp-staged-drafts
            --cpu-verify-misses --cpu-verify-workers "${NINFER_CPU_WORKERS:-16}")
[ "${NINFER_HC_INT8:-1}" = 0 ] || args+=(--hc-int8)
[ "${NINFER_NGRAM_COPIES:-1}" = 0 ] && copies=0
# NINFER_EXPERT_CACHE_MIB caps the primary's expert cache: the experts it does not hold are computed by the peer at the
# same time as its own, so a smaller cache moves expert reads from the primary's memory bus to the peer's.
[ -n "${NINFER_EXPERT_CACHE_MIB:-}" ] && args+=(--expert-cache-mib "$NINFER_EXPERT_CACHE_MIB")
# NINFER_PEER=0 leaves the peer out: the primary alone, its misses on the CPU. For measuring what the peer adds.
[ "${NINFER_PEER:-1}" = 0 ] || args+=(--peer-device 1 --peer-library "$library")
[ "$copies" = 1 ] && args+=(--ngram-draft-tokens 15)
[ -n "${NINFER_API_KEY:-}" ] && args+=(--api-key "$NINFER_API_KEY")
[ -n "${NINFER_ALLOWED_HOST:-}" ] && args+=(--allowed-host "$NINFER_ALLOWED_HOST")
if [ -n "${NINFER_CONTEXT_DIR:-}" ]; then
  mkdir -p "$NINFER_CONTEXT_DIR"
  args+=(--context-nvme-mib 65536 --context-nvme-dir "$NINFER_CONTEXT_DIR")
fi

# Swap: as in deploy/v100-qwen4/serve.sh, the n-gram table is pageable RAM and a host that swaps slows the
# first prompts after a start.
wrap=()
cgroup="$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup 2>/dev/null || true)"
swap_max="$(cat "/sys/fs/cgroup${cgroup%/}/memory.swap.max" 2>/dev/null || echo unknown)"
if [ -n "$(swapon --noheadings 2>/dev/null)" ] && [ "$swap_max" != 0 ] && [ "${NINFER_ALLOW_SWAP:-0}" != 1 ]; then
  if systemd-run --user --scope --quiet -p MemorySwapMax=0 true 2>/dev/null; then
    wrap=(systemd-run --user --scope --quiet -p MemorySwapMax=0)
  else
    echo "this host has swap and this process may be swapped: run under a unit with MemorySwapMax=0, turn swap off," >&2
    echo "or set NINFER_ALLOW_SWAP=1 to start anyway (slower first prompts)." >&2
    exit 1
  fi
fi

echo "arrangement $arrangement, profile $profile: $lanes x $context tokens, primary $primary_name, peer $peer_name, http://$host:$port" >&2
exec ${wrap[@]+"${wrap[@]}"} "$server" "${args[@]}"
