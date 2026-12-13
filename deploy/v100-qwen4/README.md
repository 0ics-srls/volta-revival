# Deploying Qwen4-35B-A3B on a Tesla V100

| File | What it is |
|---|---|
| `serve.sh` | starts `ninfer-serve` with a validated profile; every flag and switch the benchmarks used |
| `ninfer-qwen4.service` | a systemd unit around `serve.sh` (no swap allowance, restart on failure) |
| `kubernetes.example.yaml` | a Deployment, Service and Secret around `serve.sh`, with a guard for nodes that have other GPUs |

```bash
NINFER_MODEL=/srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ninfer \
NINFER_NGRAM_VOLUME=/srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ngram \
NINFER_CONTEXT_DIR=/srv/ninfer/context \
./serve.sh two-sessions
```

| Profile | Sessions x context per session | N-gram copy drafts |
|---|---|---|
| `two-sessions` (default) | 2 x 524,288 tokens | yes, while a request decodes alone |
| `one-session` | 1 x 524,288 tokens | yes |
| `four-sessions` | 4 x 262,144 tokens | no |
| `eight-sessions` | 8 x 65,536 tokens | no |

`serve.sh` refuses to start when the card is not a 32 GB Tesla V100, when the card is in use, when the server
would listen beyond the loopback address without `NINFER_API_KEY`, or when the process could be swapped out and
no no-swap scope is available. Its header lists every variable.

**Images and video.** Build the model file with the vision tower (LLM_SETUP.md, step 3c), point
`NINFER_MODEL` at it and set `NINFER_VISION=1`. Text speed is the same as without it.

**Disk.** Put `NINFER_CONTEXT_DIR` on an NVMe drive and run TRIM on it every hour. The server creates and
deletes a 64 GiB scratch file at every start, and a drive that is never told the space is free (QLC drives
above all) loses its fast write cache. On systemd:

```bash
sudo mkdir -p /etc/systemd/system/fstrim.timer.d
printf '[Timer]\nOnCalendar=\nOnCalendar=hourly\nRandomizedDelaySec=5min\nPersistent=true\n' |
  sudo tee /etc/systemd/system/fstrim.timer.d/hourly.conf
sudo systemctl daemon-reload && sudo systemctl enable --now fstrim.timer
```

How to get the model files, how to check a deployment and what numbers to expect:
[LLM_SETUP.md](../../LLM_SETUP.md) and [BENCHMARKS.md](../../BENCHMARKS.md).
