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
| `NINFER_HOST`, `NINFER_PORT`, `NINFER_API_KEY`, `NINFER_ALLOWED_HOST`, `NINFER_CONTEXT_DIR`, `NINFER_CPU_WORKERS`, `NINFER_ALLOW_SWAP` | as in `deploy/v100-qwen4/serve.sh` |

The cards are found by name, exactly one of each, and both must have under 600 MiB in use. The `NINFER_SM70_*`
switches are set only in arrangement `A`, where the primary is the V100.
