# NInfer 0.24.0-v100-qwen4.4 (Tesla V100, Qwen4-35B-A3B)

Images and video on the two-session server, with no change to text speed; same card and model, one
binary target (`ninfer-serve`, `sm_70`).

## What changed

- **`--vision` works with `--partial-ram-residency`.** Startup refused the two together because partial
  residency once lent no expert frames, and an image is encoded in lent frames. It lends them now when
  `NINFER_PARTIAL_WIDE_LEND=1` is set, as every V100 profile does for long prompts, copying the experts
  that live only in VRAM to RAM slots before their frames are used. Startup still refuses the pair
  without that variable.
- **The model file needs the vision tower.** `python -m tools.convert.add_mmproj BASE MMPROJ OUT` adds
  Unsloth's `mmproj-BF16.gguf` (0.9 GB) to the converted UD-Q6_K_XL file without converting the text
  weights again; they are copied unchanged, so text output is the same.
- **Smaller image buffers.** Start the server with `--vision --media-cache-mib 256 --media-live-mib 512`.
  The defaults (1 GiB of decoded images kept for reuse, up to 2 GiB in flight) are set aside at startup
  and would shrink the 4 GiB RAM checkpoint cache. 512 MiB still holds about forty 1024 x 1024 images.

## Measured (two sessions, 524,288-token context, 2026-12-12)

Four servers in A B B A order on the same card and disk: A without vision, B with it.

| Prompt | Prefill tok/s, A | Prefill tok/s, B |
|---|---:|---:|
| 8K | 6,572 / 6,660 | 6,596 / 6,588 |
| 30K | 6,756 / 6,755 | 6,755 / 6,758 |
| 60K | 7,037 / 7,058 | 7,053 / 7,040 |
| 121K | 6,640 / 6,625 | 6,616 / 6,620 |
| 260K | 6,181 / 6,163 | 6,164 / 6,158 |
| 500K | 5,418 / 5,414 | 5,417 / 5,412 |

| Decode | A | B |
|---|---|---|
| math / edit / code / story, tok/s | 192 / 571 / 204 / 129 | 192 / 570 / 204 / 129 |
| 24-prompt decode set, mean tok/s | 193.7 / 196.9 | 194.3 / 194.8 (same text) |
| two sessions at 121K, each | 70 / 69 | 69 (second run) |

- Expert cache 10,239 frames (every expert) on both; vision costs 10 MiB of VRAM and 0.85 GiB of pinned RAM.
- 42 of 42 image questions answered correctly: text in photos, a bar chart, an invoice, a short video,
  three images in one prompt, a follow-up turn, an image after a 30K-token document.
- A new image encodes in 0.14 to 0.2 s, a 1920 x 1080 one in 0.6 s. A repeated image comes from the
  checkpoint cache.
- While images arrive, the other session's answer decodes at about 115 tok/s instead of about 127
  beside text questions, for the few seconds the images take.

## Notes

- Run TRIM on the disk that holds the checkpoint scratch file (`--context-nvme-dir`) every hour. The
  server creates and deletes a 64 GiB file at each start, and QLC drives in particular keep their fast
  write cache only on space they know is free. On systemd: a drop-in for `fstrim.timer` with
  `OnCalendar=hourly`.
- The first image after a 500K-token request takes about 1.1 s while the expert cache refills.

Data: `docs/benchmarks/v100-qwen4/data/qwen4.4/`.
