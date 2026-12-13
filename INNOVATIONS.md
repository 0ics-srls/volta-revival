# What made it fast

These changes raised Qwen4-35B-A3B prompt processing on one Tesla V100 from about 1,300 tok/s to 7,000, and decode
speed to 200 to 570 tok/s. Each figure is the effect measured when the change landed on the same card and host.
Gains are not additive, and some figures come from profiler GPU time rather than end-to-end runs. Details and
failed attempts are in [docs/maintainer/volta-port.md](docs/maintainer/volta-port.md).

Every item is part of the deployed configuration (`deploy/v100-qwen4/serve.sh two-sessions`): on by default or
enabled by the profile's flags. Items marked *extended* build on existing engine code and state what was already
there; all other items are new.
The baseline already included FP16 tensor-core kernels for expert layers, the wide attention route, the
hyper-connection mixer, the dense tensor-core route, partial RAM residency with expert lending, the elastic
attention cache, the MTP drafter, n-gram copy drafts up to 7 tokens, partial RAM storage for the
n-gram table, and prompt calls of 8,192 tokens.

Reference times for a cold 30,600-token prompt on this card: 11.4 s with the first all-VRAM expert build, 9.42 s
at the start of kernel work, 5.47 s after the tensor-core overhaul, and 4.08 s in the best clean run (7,510 tok/s).
Before this work, the engine ran a 261K prompt at 1,285 tok/s here with Q8_0 experts.

## Prompt processing

### Keeping the model on the card

1. **Every routed expert in VRAM.** At Q8_0, the 10,240 experts occupy 32.7 GiB and about 80% fit, forcing misses
   over PCIe or onto the CPU. At Q6_K, they occupy 24.6 GiB and 10,239 stay resident alongside a 524,288-token
   context. *Extended: the 6-bit re-encoding tool and full-residency design came from NInfer-3090; items 4 to 7
   build the runtime support around it.*
2. **Streaming experts by DMA.** Before all experts fit, the copy engine streamed missing experts from pinned RAM
   on a dedicated ring concurrently with kernel execution. Together with chunked gated-delta-net kernels and
   grouped CPU experts, prompt speed at 261K rose from 1,285 to 3,128 tok/s. *Extended: the expert stream existed;
   it now supports partial RAM residency.*
3. **An attention cache that grows on demand.** The KV pool starts at 420 MiB and reclaims expert frames only as
   context grows, evicting displaced experts back to RAM. One process can expose half a million tokens of context
   while keeping every expert resident for ordinary prompts. *Extended: the elastic pool came with the Qwen4 code;
   it now supports partial RAM residency and writes displaced experts back.*
4. **Lending frames to wide calls.** A fully resident expert cache leaves no free VRAM for a wide call's workspace,
   so it lends expert frames for the call and refills them afterwards. 30K prompt: 11.4 to 9.6 s. *Extended:
   lending existed for a partly resident cache; a fully resident cache now lends as well.*
5. **Workspace from free VRAM first.** When free VRAM is sufficient, the call allocates its workspace there and
   evicts nothing.
6. **No cold start.** Start-up populates every free frame, so the first prompt finds all experts in VRAM.
7. **No staging copies.** With every expert resident, kernels read expert records in place. At 30K this saved
   545 ms in gate/up, 149 ms in down and 42 ms in staging, and merged four prompt passes into one.

### Expert layers on Volta's tensor cores

The V100 provides FP16 tensor cores only, with no integer or BF16 tensor instructions.

8. **6-bit weights decoded in registers, multiplied on the tensor cores**, at every call width. Because Q6_K
   210-byte super-blocks fit poorly in block-level kernels, warp-level kernels were written first. *Extended:
   tensor-core expert kernels existed; Q6_K now uses them at every width.*
9. **Two blocks per SM over 128 columns.** 30K: 9.42 to 8.63 s; 121K: 37.8 to 34.5 s.
10. **Native `mma.sync` m8n8k4 kernels over 128 x 256 tiles**, packing the input to FP16 once into an otherwise
    unused buffer: 557 ms faster than the prior kernels at 30K.
11. **FP16 rows for wide jobs and a pre-cast input:** 155 ms saved in down, 70 ms in gate/up.
12. **Role-split kernels.** Separate warps handle decode and multiply. Follow-up changes eliminated register spills,
    added a branch-free SiLU, ran more column passes concurrently, batched two K steps per barrier and staged
    output columns in shared memory. 30K: 5.47 to 5.04 s across the first two steps; gate/up dropped from 797 to
    774 ms with the third.
13. **Routing fused with the input cast**, scheduled on SMs left idle by routing. This removed the separate cast
    kernel and cut routing from 12.2 to 11.3 µs.

### Attention

14. **Shared key/value tiles for several queries.** First two queries per tile (15K: 5.11 to 4.58 s combined with
    item 5), then a cooperative four-query kernel keeping softmax in registers across all 32 lanes at three blocks
    per SM. Attention at 30K dropped from 935 to 619 ms. *Extended: the tensor-core wide attention kernel existed,
    handling one query per block.*
15. **Fewer instructions around the tensor-core steps.** Replacing XOR swizzles with 272-byte row strides and
    loading and widening eight code words per stage cut attention from 620 to 498 ms (30K: 5.03 to 4.89 s).
16. **Less work per block.** Resolved each block's page once, sized score rows to the call's positions, prefetched
    keys a tile ahead, used one warp to derive tile rows and widened values without a subtraction. Combined with
    the gated-delta-net work in item 20, 30K dropped from 4.49 to 4.25 s.
17. **Index scoring on the tensor cores.**

### Dense layers and the rest of the model

18. **cuBLAS in FP16 with a scale that cannot overflow**, explicit Volta algorithm selection and 8,192-token
    slices. This cut 432 ms of GPU time at 30K. Large products now run at 87 to 91 TFLOPS against about 98 from
    cuBLAS on this card. *Extended: the tensor-core route existed; FP16 output, scaling and algorithm selection
    are new.*
19. **Hyper-connections.** Coalesced 64 x 64 up kernel; FP16 weight rows; cuBLAS down product with rows padded to
    16 (140 ms saved); single-barrier partials (101 ms saved in decode); inject and gate rows folded into the
    statistics launch; up product in 8,192-column slices; INT8 mixer weights, halving memory traffic. *Extended:
    the mixer already had Volta kernels; these changes modify them.*
20. **Gated delta net.** Chunked recurrence on FP16 WMMA, helper warps in the sequential kernel, register-held
    block inverse and prefetched loads.
21. **Small kernels.** Sliding-window vectorised causal convolution (46 ms saved), prefetched 64 x 128 tensor-core
    router projection (33 ms saved) and a split direct projection kernel that eliminates register spills (56 ms
    saved in decode).

### Call structure

22. **Wide calls.** Prompts execute in calls up to 16,384 tokens. Dropping mixer temporaries before the expert
    layers cut workspace to 72 KiB per token, so a 30K prompt finishes in two calls: 4.69 to 4.52 s. *Extended:
    calls were 8,192 tokens.*
23. **The n-gram table in RAM.** The 20 GB per-layer embedding table resides in unused RAM expert slots (4.89 to
    4.69 s), while a background thread reads the next call's rows during the current call. *Extended: roughly half
    the table fit in RAM before; now all of it fits, with background reads.*
24. **A short first call when the table is cold**, preventing a wide call from stalling on disk I/O.
25. **Less work around the call.** Drafter cells are written four times wider, the conversation checkpoint copies
    its pages after the first token instead of before, and FP32 to BF16 rounding uses an add and a shift: 4.25 to
    4.10 s combined.

## Writing

From the start of kernel work to release on this model file: math 187 to 244 tok/s, edited file 325 to 571, story
112 to 138, code 204.

26. **Seven drafts per step.** The built-in MTP drafter proposes up to seven tokens and the model verifies them in
    one pass (previously two or three on V100). *Extended: the drafter existed.*
27. **Copying up to 15 tokens per step.** When output repeats existing conversation text, each step verifies up to
    15 copied tokens instead of 7, with exact verification paths widened from 8 to 16 columns. Edited file: 325 to
    445 tok/s, reaching 571 with the remaining kernel work. *Extended: copy drafts existed, capped at 7 tokens.*
28. **Copying on a multi-session server.** Copy drafting previously disabled itself whenever more than one session
    was configured; it now runs whenever a single request decodes alone. Edited file on two sessions: 346 to
    570 tok/s.
29. **Faster single-token Q6_K kernels.** In-place gate/up decode (8 to 13% faster decode); aligned-word sub-block
    decode using a funnel shift and exact bitwise bias (4 to 7%, edited file 303 to 323 tok/s); dot products
    initialised from a shared activation sum.
30. **Less per step.** Kernel changes cut decode GPU time by 12.8%. Skipping staging launches on a full cache saved
    291 ms in the decode benchmark, alongside the single-barrier hyper-connection partials and split projection
    kernel above.

## Conversation checkpoints (0.24.0-v100-qwen4.3)

31. **Checkpoints off the critical path.** A checkpoint larger than half the RAM cache used to be written to disk
    before the request finished (8.6 s at 260K, 15.9 s at 500K, up to 77 s on a busy disk). It now goes to free
    RAM, up to 4 GiB more is written later from the GPU pages the request leaves, and those extra writes wait
    until no request runs, so they never compete with the n-gram reads of a prompt or an answer: 260K 50.2 to
    44.4 s, 500K 107.8 to 94.7 s to the first token.
32. **Shared history.** The end of the history before a final user message is a checkpoint boundary of its own,
    so separate questions after one document resume from it: 0.7 to 0.8 s each after a 260K document instead
    of a full re-read.
33. **A full store keeps new conversations.** A prompt that extends an earlier request's prompt counts as a
    conversation in use, so long one-off prompts no longer crowd out its checkpoints.

## Images and video (0.24.0-v100-qwen4.4)

34. **Images without giving up experts.** The vision tower (0.85 GiB) stays in pinned RAM and streams in for
    each image; the image is encoded in expert memory lent for about 0.15 s, after the experts there that
    live only on the card are copied to RAM. Every expert stays resident the rest of the time, so prefill
    and decode are unchanged (within 0.4% from 8K to 500K tokens), and smaller image buffers keep the full
    4 GiB RAM checkpoint cache.

## Correctness

These optimisations preserve model output within rounding, enforced by the checks below.

35. **Repeatable output.** The four-query attention kernel previously built its block set in thread completion
    order, shifting about 1% of outputs by one BF16 step between runs. It now builds the set in a fixed order,
    matching the single-thread reference bit for bit at the same speed.
36. **Exhaustively checked shortcuts.** Add-and-shift BF16 rounding and branch-free SiLU were verified against the
    originals across all 2^32 inputs.
37. **Exact speculative decoding.** The model verifies every drafted or copied token, and tests check output token
    for token against plain decoding, including on a two-session server.

## Checkpoint writes beside decode (0.24.0-v100-qwen4.5)

38. **Checkpoint writes beside decode.** Background NVMe checkpoint writes previously waited until no
    request was running (`NINFER_NVME_WRITE_GATE=idle`), taking 19 to 146 s under steady traffic and
    holding GPU pages that left about 1,500 fewer experts in VRAM for the next long request. They now
    run while answers decode and pause only during prompt prefill (`NINFER_NVME_WRITE_GATE=prefill`),
    where they would compete with n-gram reads. Writes finish in 3 to 7 s with lone prefill and decode
    unchanged, while a 30K prompt after long ones drops from 6.2-6.3 to 4.2-4.3 s, two 30K prompts at
    once decode at 80 and 80 tok/s instead of 35 and 65-66, and decode at 500K context rises from
    58 and 84 to 101 tok/s.
