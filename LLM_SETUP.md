# Setting up Qwen4-35B-A3B on a Tesla V100: instructions for an LLM agent

This guide configures `ninfer-serve` for Qwen4-35B-A3B on a Tesla V100 32 GB using one of the
validated release profiles. Execute the steps in order. Each step specifies the commands to run,
the expected result and how to handle failures.

A person can follow the same steps; nothing here requires an agent.

## Ground rules

1. **Use the validated settings unchanged.** `deploy/v100-qwen4/serve.sh` contains every flag and
   switch used for the published numbers. Do not add, drop or tune flags unless the operator asks
   for an experiment, and note any change in your report.
2. **Never start the server on a busy GPU**, and never stop someone else's process to free one.
   Ask the operator.
3. **Never expose the server without an API key.** `serve.sh` refuses a non-loopback address
   without `NINFER_API_KEY`; do not work around that check.
4. **Ask before privileged or hard-to-reverse actions:** installing system packages, writing under
   `/etc` or `/opt`, enabling a systemd unit, applying Kubernetes manifests, opening a firewall
   port or deleting model files. Preparing files and showing the commands is fine without asking.
5. **Do not change GPU hardware settings** (ECC mode, clocks, power limit) unless the operator
   asks.
6. **Report measured figures, not the reference values here.** If a figure is below the reference,
   report it with its likely cause; do not round it up or omit it.
7. **Keep secrets out of repository files**, out of shell history where possible, and out of your
   report.

## What you are building

| Piece | What | Size |
|---|---|---|
| `build-v100/apps/ninfer-serve` | the server, compiled for `sm_70` | 0.6 GB; its build tree can reach 20 GB |
| `Qwen4-35B-A3B-UD-Q6_K_XL-0000{1,2}-of-00002.gguf` | Unsloth's GGUF, the source of the next two files | 52.2 GB |
| `qwen4_35b_a3b_ud_q6_k_xl.ninfer` | the model that is served: the GGUF's weights, repacked | 30.8 GB |
| `qwen4_35b_a3b_ud_q6_k_xl.ngram` | the model's n-gram embedding table, in its own file | 21.8 GB |
| `mmproj-BF16.gguf` | Unsloth's vision tower (only for images) | 0.9 GB |
| `qwen4_35b_a3b_ud_q6_k_xl_vision.ninfer` | the model with the vision tower added (only for images) | 31.7 GB |
| context folder | conversation checkpoints (optional disk tier) | up to 64 GB |

You can delete the GGUF files after the two converted files are written and the server starts from
them. Ask first.

## Step 1. Check the machine

Run these commands and check the output against the table below.

```bash
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,ecc.mode.current,pcie.link.gen.current,pcie.link.width.current,power.limit --format=csv
nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1
nvcc --version | tail -2            # or: ls /usr/local/ | grep cuda
nproc; free -g | sed -n 2,3p; swapon --show
df -h .                              # and the drive that will hold the models
uname -r; . /etc/os-release && echo "$PRETTY_NAME"
python3 --version
```

| Requirement | Good | If not |
|---|---|---|
| GPU | a `Tesla V100` with 32,768 MiB, `memory.used` under about 600 MiB | A 16 GB V100 is not supported by these profiles. A busy card: stop and ask. |
| CUDA toolkit | 12.8 or 12.9 | CUDA 13 cannot compile for this card. Install 12.8, or build inside `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04`. |
| Host RAM | about 27 GiB free for the server with `two-sessions` (21 GiB with `one-session`); 32 GB on a dedicated machine, 64 GB as tested | With less, the server refuses to start or keeps less of the n-gram table in RAM. Report the free memory (`free -g`) and ask. |
| CPU | 16 cores were used for the reference | Fewer cores still work; set `NINFER_CPU_WORKERS` to the number of physical cores. |
| Disk | NVMe; about 130 GB free for the GGUF, the converted files and the build tree (75 GB once the GGUF is deleted), plus up to 64 GB if the disk checkpoint tier is used | A slow disk makes long prompts slower: the n-gram table is read from it. |
| OS | Linux; the reference is Ubuntu 24.04 | Other distributions need the same libraries (step 2). |
| Python | 3.11 or newer | The conversion in step 3 needs PyTorch, NumPy and safetensors in a virtual environment; the benchmark tool needs nothing beyond the standard library. |

Record the V100's index and UUID, whether swap is enabled, and whether other GPUs are present; you
need these values later.

A V100 is passively cooled. During the first benchmark, confirm that chassis airflow keeps it from
throttling by running
`nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.active --format=csv -l 5`. Any
thermal throttle invalidates the timings.

## Step 2. Build the server

Install required system packages (ask first):

```bash
sudo apt-get update
sudo apt-get install --yes build-essential gcc-13 g++-13 cmake ninja-build pkg-config \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libcurl4-openssl-dev libzstd-dev
```

Build only the server target:

```bash
scripts/v100_build.sh ninfer-serve
```

The first build compiles several hundred CUDA kernels and can take an hour, limiting parallelism to
available host RAM; do not run it while someone is benchmarking on the same machine. Warnings from
`nvcc` that offline compilation for `sm_70` is deprecated are expected. Do not build the `all` or
`ninfer_tests` targets for a deployment.

Expected result: `build-v100/apps/ninfer-serve` exists and `build-v100/apps/ninfer-serve --version`
prints `ninfer-serve 0.24.0-v100-qwen4.5`.

To build in a container instead of on the host:

```bash
docker run --rm -v "$PWD":/src -w /src nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu24.04 bash -c '
  apt-get update && apt-get install -y --no-install-recommends cmake ninja-build pkg-config \
    libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libcurl4-openssl-dev libzstd-dev &&
  scripts/v100_build.sh ninfer-serve'
```

The resulting binary requires matching runtime libraries on the target host (on Ubuntu 24.04:
`libavcodec60 libavformat60 libavutil58 libswscale7 libcurl4t64 libgomp1` and the CUDA 12.8
runtime).

## Step 3. Get the model files

### 3a. Download Unsloth's UD-Q6_K_XL GGUF

```bash
pip install -U huggingface_hub          # provides the `hf` command
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir /srv/ninfer/gguf
```

Verify the downloaded files:

| File | Bytes | SHA-256 starts with |
|---|---|---|
| `UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 | `106ea147064cf7844dd3` |
| `UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d` |

```bash
cd /srv/ninfer/gguf/UD-Q6_K_XL && sha256sum *.gguf
```

If the sizes or checksums differ (Unsloth has replaced the files since), stop and tell the
operator: a different file was not benchmarked. Hugging Face may cap one connection at about
20 MB/s, in which case the download takes 45 minutes.

### 3b. Convert to server format

The server reads its native format, not GGUF. Conversion repacks weights without changing any
value: routed experts are grouped into one record per expert, and the n-gram embedding table goes
into a separate file. It requires Python 3.11 or newer with PyTorch (the CPU build suffices),
NumPy and safetensors, and no GPU:

```bash
python3 -m venv /srv/ninfer/venv
/srv/ninfer/venv/bin/pip install numpy safetensors
/srv/ninfer/venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu

cd /path/to/this/checkout
/srv/ninfer/venv/bin/python -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu \
    --model /srv/ninfer/gguf/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
    --out /srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ninfer \
    --ngram-out /srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ngram
```

Pass only the first part; the converter locates the second automatically. It prints 859 lines, one
per tensor group: all 40 expert layers must show `ggml_rec_q6_k_q6_k`, and the drafter's layer
must show `ggml_rec_q8_0_q8_0`. On 16 cores the reference run took about 7 minutes (4.5 minutes
for the model file, then the n-gram table).

Expected result: exit status 0, a `.ninfer` file of 30,780,868,352 bytes and a `.ngram` file of
21,845,827,584 bytes.

`--model` also accepts the Hugging Face URL of the first part, streaming the GGUF via range
requests without storing it on disk, at the cost of a much longer run.

The repository also includes `tools/convert/requant_experts.py`, which re-encodes the experts of
NInfer-3090's published Q8_0 model to Q6_K. That file benchmarks the same (BENCHMARKS.md,
section 5) but takes more steps; use the Unsloth route unless the operator asks otherwise.

### 3c. Add the vision tower (only if the operator wants images)

Ask the operator first. The vision file is 31.7 GB on top of the text model; text speed is the same
with it (BENCHMARKS.md, section 12).

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir /srv/ninfer/gguf
/srv/ninfer/venv/bin/python -m tools.convert.add_mmproj \
    /srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ninfer /srv/ninfer/gguf/mmproj-BF16.gguf \
    /srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl_vision.ninfer
```

`mmproj-BF16.gguf` is 902,822,144 bytes. The tool copies every text weight unchanged and adds 333
vision objects; it ends with `wrote .../qwen4_35b_a3b_ud_q6_k_xl_vision.ninfer` after about 3 minutes.
Expected result: a file of 31,674,116,608 bytes. The `.ngram` file stays the same.

## Step 4. Choose a profile

| Profile | Sessions x context | Choose it when |
|---|---|---|
| `two-sessions` | 2 x 524,288 tokens | the default: long contexts, and a second request should not wait behind the first |
| `one-session` | 1 x 524,288 tokens | strictly one request at a time is wanted; further requests queue (up to 16, for up to 10 minutes) |
| `four-sessions` | 4 x 262,144 tokens | several agents work in parallel and 262K tokens each is enough |
| `eight-sessions` | 8 x 65,536 tokens | many short conversations; slowest for a single request |

Default to `two-sessions` if the operator did not specify a profile. A lone request runs as fast
on it as on `one-session`.

## Step 5. First start, by hand

Start the server in a terminal multiplexer or in the background with output redirected to a log
file:

```bash
export NINFER_MODEL=/srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ninfer
export NINFER_NGRAM_VOLUME=/srv/ninfer/models/qwen4_35b_a3b_ud_q6_k_xl.ngram
export NINFER_CONTEXT_DIR=/srv/ninfer/context        # optional: checkpoints on NVMe
# export NINFER_GPU=<index or UUID>                  # required when the host has more than one V100
nohup deploy/v100-qwen4/serve.sh two-sessions > ninfer-qwen4.log 2>&1 &
```

For images, set `NINFER_MODEL` to the `_vision.ninfer` file and add `export NINFER_VISION=1`. The log
then also shows `vision: tower warmed up in 0.2 s` (0.8 s on a cold start).

The script checks the GPU, sets the switches and binds `127.0.0.1:8080`. Start-up takes about 65
seconds. Poll readiness instead of using a blind sleep:

```bash
timeout 300 bash -c 'until curl -sf http://127.0.0.1:8080/health >/dev/null; do sleep 3; done' && echo ready
```

Check the log for these lines (numbers from the two-session profile on the reference host):

```text
expert cache: 10239 frames (24.61 GiB, 100.0% of the 10240 routed experts); KV 1048576 tokens INT8, 420 MiB backed
engine ready | Qwen4-35B-A3B | total 1m 4.7s
```

| In the log | Meaning | Action |
|---|---|---|
| `100.0% of the 10240 routed experts` | every expert is in VRAM | good |
| a lower percentage on `two-sessions` or `one-session` | something else holds VRAM, or the wrong model file is loaded | check `nvidia-smi`; check that the converted UD-Q6_K_XL file is the one served |
| `RAM: the memory-lock limit is ... Continuing anyway` | expected with these profiles | none |
| `planned N experts in VRAM but the expert cache holds M` | start-up sizing failed | report it with the full line; do not retry with other flags |
| the process exits during start | usually host RAM | read the last 30 lines; report the `RAM ledger` line |

Run a smoke test:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
  "max_tokens": 16, "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

Expected result: HTTP 200 with `choices[0].message.content` equal to `ready`.

With `NINFER_VISION=1`, also send an image. Make a test card with any tool (a red circle and the words
`TEST CARD 7`), then:

```bash
img=$(base64 -w0 card.png)
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$img"'"}},
    {"type": "text", "text": "What color is the shape and what does the text say?"}]}],
  "max_tokens": 48, "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

Expected result: the answer names red and `TEST CARD 7`; the log shows `vision: 1 image(s), N tokens
encoded in ... ms` (about 140 to 200 ms for an image up to 1024 x 1024).

## Step 6. Validate against the reference

Run the quick check (about two minutes):

```bash
tools/v100/qwen4_bench.py single out/check.jsonl --cold 2k,8k,30k --warm ''
```

Run the full published suite (about 8, 3 and 12 minutes):

```bash
tools/v100/qwen4_bench.py single     out/one-request.jsonl  --gpu <index>
tools/v100/qwen4_bench.py decode-set out/decode-set.jsonl
tools/v100/qwen4_bench.py multi      out/two-requests.jsonl --gpu <index> --sessions 1,2 --lengths 2048,30000,121000,500000
```

Each command prints its tables on completion. Pass `--api-key` if the server requires a key.

**Required on any hardware** (if any fails, the deployment is incorrect regardless of speed):

- every row reports `correct`, and the `edit` case reports `exact: yes`;
- under `two-sessions` or `one-session`, `edit` is clearly faster than `math` (confirming copy
  drafts are active);
- no request fails.

**Reference figures** (`two-sessions`; the reference card runs with ECC off, its memory clock at
1,053 MHz and a PCIe Gen3 x8 link):

| Measure | Reference |
|---|---|
| decode set, 24 prompts | 199 tok/s mean (145 to 280) |
| decode, edit / code / math / story | 571 / 204 / 164 to 192 / 129 tok/s |
| 2K prompt, time to first token | 0.47 to 0.80 s |
| 8K prompt | 1.33 s |
| 30K prompt | 4.1 to 4.6 s (the first long prompt after a start can take about 5.5 s while the n-gram table is still loading into RAM) |
| 60K prompt | 8.5 s |
| 121K prompt | 18.4 s |
| 260K prompt | 44 s |
| 500K prompt | 95 s |
| two 30K prompts at once | both first tokens at 9.2 s, 77 tok/s each |

Speed depends on memory clock, PCIe link, disk and free RAM, so another host will not reproduce
these figures exactly. If a figure is more than about 15% below reference, check the following:

| Symptom | Likely cause | Check |
|---|---|---|
| everything slower, power below the limit | thermal throttling | `nvidia-smi --query-gpu=temperature.gpu,clocks_throttle_reasons.active --format=csv` |
| everything somewhat slower, no throttling | stock memory clock and ECC on | `nvidia-smi --query-gpu=ecc.mode.current --format=csv`; report it, do not change it |
| the first prompts after a start are seconds slower, later ones are fine | the n-gram table was swapped out | `grep VmSwap /proc/$(pgrep -x ninfer-serve)/status` should be 0 kB |
| long prompts slower, short ones fine | slow disk or little free RAM (n-gram rows read from disk) | the server log's `n-gram rows ... block reads, N s` per request |
| long prompts slower with a narrow PCIe link | expert streaming over the link | `pcie.link.width.current` |
| the edit case as slow as on `four-sessions` (about 346 tok/s) | copy drafts off | the profile name; the binary's version (copy drafts above one session need `qwen4.2`) |

The second row is an expectation rather than a measurement: the reference card was not benchmarked
at stock settings.

Stop the hand-started server before deploying a service: run `kill <pid>` and wait until
`nvidia-smi --query-compute-apps=pid --format=csv,noheader` no longer lists it.

## Step 7. Deploy

Ask the operator which deployment form they want; both use the same launcher.

### systemd

1. Place the checkout at `/opt/ninfer`, or edit the paths in
   `deploy/v100-qwen4/ninfer-qwen4.service`.
2. Create the service user and API key file:
   ```bash
   sudo useradd --system --home /srv/ninfer --shell /usr/sbin/nologin ninfer
   sudo install -d -o ninfer -g ninfer /srv/ninfer/context
   sudo install -d -m 0750 /etc/ninfer
   printf 'NINFER_API_KEY=%s\n' "$(openssl rand -hex 24)" | sudo install -m 0600 /dev/stdin /etc/ninfer/qwen4.env
   ```
   Confirm that `ninfer` can read the model files and use the GPU with `sudo -u ninfer nvidia-smi`.
3. Install and start the unit:
   ```bash
   sudo cp deploy/v100-qwen4/ninfer-qwen4.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now ninfer-qwen4
   journalctl -u ninfer-qwen4 -f
   ```
4. The unit sets `MemorySwapMax=0`, preventing the swap problem noted in step 6.
5. On hosts with several V100s, set `NINFER_GPU` in the unit to the card's UUID.

### Kubernetes

1. Edit `deploy/v100-qwen4/kubernetes.example.yaml` to set the node name, both host paths,
   `V100_UUID`, the Service name in `NINFER_ALLOWED_HOST`, and the Secret's key.
2. Run `kubectl apply --dry-run=server -f ...` first, then apply.
3. On a multi-GPU node the device plugin can hand the pod any free card. The start script rejects
   any card whose UUID is not `V100_UUID`, and the pod restarts until it receives the right one.
   If it never does, another workload holds the V100: report it.
4. Keep the Deployment's `Recreate` strategy. Do not switch to a rolling update: two servers do
   not fit on one card.

### After either

- Health: `GET /health` returns `{"status":"ok"}` without a key.
- Clients connect to `http://<host>:8080/v1` with `Authorization: Bearer <key>`. The server
  accepts requests whose `Host` header is an IP address, the machine's own name or a name listed
  in `NINFER_ALLOWED_HOST`.
- Run the quick check from step 6 against the deployed address (`--url`, `--api-key`).

## Step 8. Operations

| Task | How |
|---|---|
| Change profile | change the profile name in the unit or manifest and restart; a restart takes about 65 s and ends requests in flight |
| See what a request cost | each request logs `request: N prompt + M generated tokens; prefill X s, decode Y s (Z tok/s); expert cache ...` |
| Free the GPU | stop the service; confirm with `nvidia-smi` |
| Upgrade | build the new version beside the old one, run step 6 on it by hand on the freed GPU, then switch the path |
| Roll back | point the unit or manifest at the previous build and restart |
| Keep the disk fast | run TRIM every hour on the drive of `NINFER_CONTEXT_DIR` (deploy/v100-qwen4/README.md shows the systemd timer); check with `systemctl list-timers fstrim.timer` |
| Control NVMe checkpoint writes | set `NINFER_NVME_WRITE_GATE=prefill` (default: run beside decode, pause during prefill), `idle` (wait until no request runs), or `never` |

Known limits to communicate to the operator:

- Images and video need the vision file and `NINFER_VISION=1`; they were measured with `two-sessions`.
  While images are being encoded, the other session's answer decodes about 10% slower for those seconds.
- A request processed alongside another can produce different greedy text than the same request
  alone (rounding differences from how the prompt is cut into calls); both outputs are valid.
- With `NINFER_CONTEXT_DIR`, the checkpoint of a prompt above about 250K tokens is written to disk
  between requests; under continuous load, the request that needs its space waits for the rest of it.
  Without it, checkpoints live in 4 GiB of RAM and long conversations are re-read more often.
- A long document and its question sent in one message share no checkpoint with the next question
  about that document unless the client marks the end of the document as a cache breakpoint.
- Two contexts of about 500K tokens decoding simultaneously run at about 28 tok/s each.

## Step 9. Report

Report to the operator in this order:

1. Running deployment: version, profile, GPU (name and UUID), address and supervision method.
2. Measured benchmark tables alongside the reference figures, with the hardware facts from step 1
   (ECC mode, PCIe link, CPU, RAM, disk).
3. Any deviations: flags you changed, checks you skipped, figures below reference with their
   likely cause, and any log warnings you did not understand.
4. Where the key is stored (not the key itself) and how to restart, stop and roll back.
