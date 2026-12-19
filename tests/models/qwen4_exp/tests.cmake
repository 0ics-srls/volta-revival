# Qwen3.8-Flash-Next (qwen4exp). Host only: the n-gram hash against its fixture, and the n-gram
# volume reader on a synthetic volume. GPU, real artifact (skips without
# NINFER_TEST_QWEN4EXP_ARTIFACT): the whole forward pass, teacher-forced scoring, block taps, the
# decode-path KLD gate (--kld-base, scored by ninfer-perplexity's evaluation code) and the bitwise
# identities of the shared expert on its side stream (--shared-expert-stream) and of the GDN's tiled
# head map (--gdn-head-map: prefill, a verification round with its fold, and decode logits).
ninfer_add_test(ninfer_qwen4_exp_ngram_hash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_hash.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Host only, header only: the draft-length policies (the EMA rule the Program uses and Basalt's
# joint-acceptance rule with its adaptive threshold and the window --mtp-joint-acceptance verifies).
# Host only, header only: the expert record formats the loader accepts for an MTP drafter bank.
ninfer_add_test(ninfer_qwen4_exp_drafter_formats_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_drafter_formats.cpp"
  LIBRARIES ninfer_artifact)

ninfer_add_test(ninfer_qwen4_exp_draft_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_policy.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: the DFlash2 drafter's history checks (when its rings continue a call, when it can draft).
ninfer_add_test(ninfer_qwen4_exp_dflash2_history_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_history.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: the CPU miss service's error word (--cpu-verify-misses,
# --prefill-cpu-share): a code a thrown call left behind does not fail the next healthy call.
ninfer_add_test(ninfer_qwen4_exp_cpu_error_word_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_error_word.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: a constrained MTP verification's window (--mtp-constrained): the
# positions before the first dead-end grammar mask.
ninfer_add_test(ninfer_qwen4_exp_constrained_window_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constrained_window.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_qwen4_exp_ngram_volume_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_volume.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT): under ctest the chat fixture,
# prefilled once and again with its last 4 tokens decoded one call each; the last decode's top token
# must equal the single prefill's. Run by hand it takes any token list and its taps.
ninfer_add_test(ninfer_qwen4_exp_forward_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_perplexity_evaluation ninfer_core
  TEST_ARGS "@${PROJECT_SOURCE_DIR}/tests/fixtures/qwen4_exp/ppl_tokens-chat.ids" --decode 4)
set_tests_properties(ninfer_qwen4_exp_forward_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): verification reproduces one-column
# decode bit for bit and its commit leaves the decode's state; the drafter's fusion, MoE and head
# against FP64 oracles on its tapped inputs; the shared expert stream leaves the prompt's logits and
# the drafter's step bitwise unchanged.
ninfer_add_test(ninfer_qwen4_exp_mtp_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)
set_tests_properties(ninfer_qwen4_exp_mtp_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Host only: a lane's three-axis RoPE positions (media prompts, later tokens at index + delta,
# pooled-block starts, call and MTP sub-chunk staging) and a call's visual columns.
ninfer_add_test(ninfer_qwen4_exp_rope_positions_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_positions.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

# GPU, real artifact with the vision tower (skips otherwise): the encode the Program runs (the tower
# streamed from the pinned block through a window) against an independent FP64 oracle on three
# images, with two negative controls the criterion must reject.
ninfer_add_test(ninfer_qwen4_exp_vision_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)
set_tests_properties(ninfer_qwen4_exp_vision_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the vision tower (skips otherwise): images through the public Engine
# (placement of the image tokens and their M-RoPE positions, answers on the example images, MTP
# exactness with images in context); --kv-cycle and --bench modes.
ninfer_add_test(ninfer_qwen4_exp_vision_engine_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_engine_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_model_loading ninfer_core)
set_tests_properties(ninfer_qwen4_exp_vision_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Host only: the expert cache (LFRU against the replay tool's decisions, frames, the controller and
# the warm-start state file) and the startup memory plans (RAM ledger, VRAM sizing, control law).
ninfer_add_test(ninfer_qwen4_exp_expert_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_cache.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# Host only: partial RAM residency's bookkeeping (--partial-ram-residency): a layer's RAM slots, the
# swap plan's write-backs and admissions, and random evict/admit rounds in which every expert keeps a
# valid copy and no frame is reused under a write-back.
ninfer_add_test(ninfer_qwen4_exp_ram_slots_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ram_slots.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

# GPU, no model: ExpertResidency::lend with partial RAM residency, small records and a layer without a RAM slot to
# give. The lend takes a run whose experts all have a slot; a refused one changes nothing; every expert keeps a
# valid copy throughout.
ninfer_add_test(ninfer_qwen4_exp_residency_lend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_residency_lend.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

ninfer_add_test(ninfer_qwen4_exp_memory_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_plan.cpp"
  LIBRARIES ninfer_model_loading ninfer_core)

# Host only: the Program's planned device terms computed from the options and the configuration
# and their startup checks (the shared expert's side-stream workspace against the Linear Op's own
# capacity; a constrained verification's grammar masks; the joint-acceptance draft probabilities).
ninfer_add_test(ninfer_qwen4_exp_program_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_plan.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops ninfer_core)

# Host only: the context cache's Host tier (slabs, checkpoints sharing KV pages, release quotes and
# sets, lineage recovery loss), the RAM ledger's sizing of it beside the experts, and the context
# store's checkpoint images (round trip, refusals, no-room and failing-tier misses).
ninfer_add_test(ninfer_qwen4_exp_context_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_cache.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# GPU, no artifact: the context cache's Host tier background writes, and its NVMe tier on a scratch
# file (RAM frames, write-through and eviction, direct captures, host I/O, a failing disk, no
# frames); --bench DIR [MiB] measures it.
ninfer_add_test(ninfer_qwen4_exp_nvme_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvme_tier.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
set_tests_properties(ninfer_qwen4_exp_nvme_tier_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT): the M1 gates through the public
# Engine (placement invariance across cold, warm, warm-started and small expert caches; the RAM
# ledger's refusal; the elastic KV pool's grow/shrink cycle within the VRAM budget) and, with
# --bench, the decode measurements.
# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT): two lanes through the public
# Engine (--exact: every request's greedy ids against the same request on a one-lane Engine, with
# the context cache and a cancelled lane; --bench: requests in flight at once). Under ctest --exact;
# standalone, so a script runs it by path with its own arguments.
ninfer_add_test(ninfer_qwen4_exp_lanes_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lanes_real.cpp"
  STANDALONE
  LIBRARIES ninfer_engine ninfer_artifact ninfer_core
  TEST_ARGS --exact)
# NINFER_NGRAM_COLD_RAMP=0, as the release runs it: on sm_70 the prefill's FP16 tensor-core expert kernels are chosen
# by call and job width, so a prompt read as the cold ramp's three calls and as one call differs in rounding (not a
# wrong result; RELEASE_NOTES_0.24.0-v100-qwen4.1.md). The ramp off keeps each prompt's calls the same on one lane
# and on two, and the test on what it is for: a lane, the context cache or a cancellation changing another's ids.
set_tests_properties(ninfer_qwen4_exp_lanes_real_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_NGRAM_COLD_RAMP=0")

ninfer_add_test(ninfer_qwen4_exp_engine_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_ops ninfer_core)
# NINFER_SM70_MOE_EXPERT_HMMA=0: the placement gates compare a full expert cache with a small, evicting one, whose
# prefill calls and expert jobs have other widths. On sm_70 the FP16 tensor-core expert kernels are chosen by those
# widths and round differently (not a wrong result; RELEASE_NOTES_0.24.0-v100-qwen4.1.md), so the gates run on the
# canonical route, where the placement alone can change an id. The tensor-core route runs in the --cache variant below.
set_tests_properties(ninfer_qwen4_exp_engine_real_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_SM70_MOE_EXPERT_HMMA=0")

# GPU, real artifact (skips otherwise): the engine test's --cache mode in the shipped configuration, as the release
# verifies it: the context cache's exact hit, resume and cancellation against the cold run.
ninfer_add_test_variant(ninfer_qwen4_exp_engine_cache_real_test
  ninfer_qwen4_exp_engine_real_test --cache)
set_tests_properties(ninfer_qwen4_exp_engine_cache_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): the same --cache checks with NINFER_PARK_LANE=1. A finished conversation stays
# parked in VRAM: a request that continues it copies at most one page of Main KV Host->VRAM, with the cold run's tokens,
# and a second long conversation in a pool that holds one evicts the parked first.
ninfer_add_test_variant(ninfer_qwen4_exp_engine_park_real_test
  ninfer_qwen4_exp_engine_real_test --cache)
set_tests_properties(ninfer_qwen4_exp_engine_park_real_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_PARK_LANE=1")

# GPU, real artifact with the MTP drafter (skips otherwise): mtp_constrained_matches_plain, the
# engine test's --mtp-constrained mode. A greedy JSON-schema request under --spec mtp's default (MTP
# rounds, a grammar mask per verified position) gives the ids of --no-mtp-constrained's plain rounds.
ninfer_add_test_variant(ninfer_qwen4_exp_mtp_constrained_test
  ninfer_qwen4_exp_engine_real_test --mtp-constrained)
set_tests_properties(ninfer_qwen4_exp_mtp_constrained_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): ngram_exact, the engine test's --ngram-exact mode.
# "Return this file" with --ngram-draft-tokens 15 beside MTP, from the prompt and from a numbered tool result
# (the Frontend's de-numbered source): greedy ids equal plain greedy, copies accepted, at most 7 a round.
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_copy_test
  ninfer_qwen4_exp_engine_real_test --ngram-exact)
set_tests_properties(ninfer_qwen4_exp_ngram_copy_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): partial_ram_residency_matches_full, the engine test's
# --partial-ram-exact mode. Greedy ids with --partial-ram-residency (RAM slots for the experts the
# VRAM cache does not hold, write-backs before a frame is reused) on a small expert cache equal those
# with every bank pinned, and at least one promotion copied a slot a write-back had filled.
ninfer_add_test_variant(ninfer_qwen4_exp_partial_ram_residency_test
  ninfer_qwen4_exp_engine_real_test --partial-ram-exact --expert-cache-mib 4096 --generate 256)
set_tests_properties(ninfer_qwen4_exp_partial_ram_residency_test PROPERTIES SKIP_RETURN_CODE 77)
# The same with MTP and --cpu-verify-misses on the partial Engine (the CPU reads RAM slots).
ninfer_add_test_variant(ninfer_qwen4_exp_partial_ram_residency_cpu_test
  ninfer_qwen4_exp_engine_real_test --partial-ram-exact --mtp 3 --cpu-verify-misses
          --expert-cache-mib 4096 --generate 256)
set_tests_properties(ninfer_qwen4_exp_partial_ram_residency_cpu_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): hot_embedding_matches_plain, the engine test's
# --hot-embedding-exact mode. Greedy ids with --hot-embedding-rows 8192 (the embedding's first rows in
# VRAM, the rest read from pinned RAM) equal those with the whole table in VRAM.
ninfer_add_test_variant(ninfer_qwen4_exp_hot_embedding_test
  ninfer_qwen4_exp_engine_real_test --hot-embedding-exact 8192)
set_tests_properties(ninfer_qwen4_exp_hot_embedding_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): gdn_head_map_matches_copies, the engine
# test's --gdn-head-map-exact mode. Greedy ids with --gdn-head-map (the GDN's 16 key heads read in
# place, MTP's replay records holding 16 key heads) equal those with the q/k copies, MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_gdn_head_map_test
  ninfer_qwen4_exp_engine_real_test --gdn-head-map-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_gdn_head_map_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): moe_precast_matches_plain, the engine
# test's --moe-precast-exact mode. Greedy ids with --moe-precast-input (each routed-expert call casts
# its input to A8 once) equal those of the per-block casts, prefill, decode and MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_moe_precast_test
  ninfer_qwen4_exp_engine_real_test --moe-precast-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_moe_precast_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): moe_gate_up_registers_matches_plain, the
# engine test's --moe-gate-up-registers-exact mode. Greedy ids with --moe-gate-up-registers (and the
# --moe-precast-input it needs) equal those of the staged gate/up kernel, MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_moe_gate_up_registers_test
  ninfer_qwen4_exp_engine_real_test --moe-gate-up-registers-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_moe_gate_up_registers_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): moe_fused_route_matches_plain, the engine
# test's --moe-fused-route-exact mode. Greedy ids with --moe-fused-route (decode-width calls route and
# dispatch in one launch) equal those of the two-launch route, MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_moe_fused_route_test
  ninfer_qwen4_exp_engine_real_test --moe-fused-route-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_moe_fused_route_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): cpu_verify_misses_matches_plain, the
# engine test's --cpu-verify-misses-exact mode. Greedy ids with --cpu-verify-misses (each
# verification's misses partly computed on the CPU worker team) equal those of the GPU-only
# verification, and so do the MTP rounds, drafts and acceptances; the CPU must serve at least one
# expert. A 4 GiB expert cache (about 2,700 of the 24,576 experts) keeps verification misses common.
ninfer_add_test_variant(ninfer_qwen4_exp_cpu_verify_misses_test
  ninfer_qwen4_exp_engine_real_test --cpu-verify-misses-exact --mtp 3 --expert-cache-mib 4096)
set_tests_properties(ninfer_qwen4_exp_cpu_verify_misses_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): mtp_repeat_matches, the engine test's --mtp-repeat mode.
# Six cold Engines of the same options, the same 300-token prompt: the same greedy ids and the same MTP rounds, drafts
# and acceptances every time. Before the catch-up had its own RoPE words, the next round restaged them while the
# catch-up's upload was still queued, so its drafter cells took the next position's RoPE when the GPU ran behind the
# host: 1 to 4 of 6 runs drafted otherwise (the ids the same).
ninfer_add_test_variant(ninfer_qwen4_exp_mtp_repeat_test
  ninfer_qwen4_exp_engine_real_test --mtp-repeat 6 --mtp 3)
set_tests_properties(ninfer_qwen4_exp_mtp_repeat_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)

# GPU, real artifact (skips otherwise): prefill_cpu_share_matches_plain, the engine test's
# --prefill-cpu-share-exact mode. Greedy ids with --prefill-cpu-share 0.6 equal those of the GPU-only
# prefill for a 300-token prompt (one static call: each layer hands 3 / 5 of its misses, the
# fewest-column ones of at most 8, to the CPU worker team beside the GPU's staging) and 1,024- and
# 2,048-token prompts (one streamed call each, whose stream leaves each layer's predicted-cold
# experts out for the share). The CPU must serve at least one expert and a stream must leave one
# out. A 4 GiB expert cache keeps prefill misses common.
ninfer_add_test_variant(ninfer_qwen4_exp_prefill_cpu_share_test
  ninfer_qwen4_exp_engine_real_test --prefill-cpu-share-exact --expert-cache-mib 4096
          --prompt-lengths 300,1024,2048)
# NINFER_SM70_MOE_EXPERT_HMMA=0: the CPU's experts are the canonical sums; on sm_70 the GPU-only prefill they are
# compared with would run the FP16 tensor-core expert kernels, which round differently (not a wrong result;
# RELEASE_NOTES_0.24.0-v100-qwen4.1.md). On the canonical route the share alone can change an id.
set_tests_properties(ninfer_qwen4_exp_prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_SM70_MOE_EXPERT_HMMA=0")

# GPU, real artifact (skips otherwise): ngram_flag_wait_matches_split, the engine test's
# --ngram-flag-wait-exact mode. Greedy ids with --ngram-flag-wait (each decode round one graph whose
# wait kernel holds the PLE layer back until the host has read the round's n-gram rows and raised a
# mapped flag) equal those of the two graphs around the host's read. The first runs plain rounds
# only (at least one must run as one graph); the second (with the MTP drafter, skips without it) adds
# the verifications, compares their rounds, drafts and acceptances, and needs at least one
# verification run as one graph.
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_flag_wait_test
  ninfer_qwen4_exp_engine_real_test --ngram-flag-wait-exact)
set_tests_properties(ninfer_qwen4_exp_ngram_flag_wait_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_flag_wait_mtp_test
  ninfer_qwen4_exp_engine_real_test --ngram-flag-wait-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_ngram_flag_wait_mtp_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): ngram_row_cache_matches_mapped, the engine test's
# --ngram-row-cache-exact mode. With the n-gram table mapped as serve.sh maps it, NINFER_NGRAM_ROW_CACHE=1 keeps the
# rows of decode and verification calls in the host row cache: the same prompt twice gives the greedy ids, MTP
# rounds, drafts and acceptances of the Engine that copies every row from the mapping, and the second request's rows
# come from the cache.
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_row_cache_test
  ninfer_qwen4_exp_engine_real_test --ngram-row-cache-exact --mtp 3 --prompt-lengths 300,300)
set_tests_properties(ninfer_qwen4_exp_ngram_row_cache_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_NGRAM_MAPPED=1")
# The same with NINFER_LEAN_RESERVES=1 (the reference Engine's volume has no row cache) and NINFER_NGRAM_WARM=1 (each
# Engine asks the whole table into the page cache at startup): the same ids, rounds, drafts and acceptances.
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_row_cache_lean_test
  ninfer_qwen4_exp_engine_real_test --ngram-row-cache-exact --mtp 3 --prompt-lengths 300,300)
set_tests_properties(ninfer_qwen4_exp_ngram_row_cache_lean_test PROPERTIES SKIP_RETURN_CODE 77
  ENVIRONMENT "NINFER_NGRAM_MAPPED=1;NINFER_LEAN_RESERVES=1;NINFER_NGRAM_WARM=1")

# GPU, real artifact with the MTP drafter (skips otherwise): gdn_async_commit_matches_serial, the
# engine test's --gdn-async-commit-exact mode. Greedy ids with --gdn-async-commit (a continuing
# verification commit folds its GDN columns on a side stream; the next round's front waits for it)
# equal those of the fold on the device stream, and so do the MTP rounds, drafts and acceptances; at
# least one fold must run on the side stream.
ninfer_add_test_variant(ninfer_qwen4_exp_gdn_async_commit_test
  ninfer_qwen4_exp_engine_real_test --gdn-async-commit-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_gdn_async_commit_test PROPERTIES SKIP_RETURN_CODE 77)

# Host only: the refusal-steering control vector reader (--graft NAME=PATH on Qwen3.8-Flash-Next).
# GGUF files written in memory: a valid one, its normalisation and digest, and every refusal.
ninfer_add_test(ninfer_qwen4_exp_steering_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_steering.cpp"
  LIBRARIES ninfer_model_loading)

# Host only: the LoRA adapter loader (--lora NAME=DIR on Qwen3.8-Flash-Next) on a small geometry: the
# three targets, the GDN out_proj's value-head reorder, the routed ablation, the digest, every refusal.
ninfer_add_test(ninfer_qwen4_exp_lora_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora.cpp"
  LIBRARIES ninfer_model_loading ninfer::json)

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT and NINFER_TEST_STEERING_VECTOR, a
# GGUF control vector for the model): refusal steering (--graft NAME=PATH) through the Engine. The
# steered and unsteered ids differ; the two decode side by side in two lanes with each one's solo
# ids; and the context cache keeps them apart (a steered prompt is reused by steered requests only).
ninfer_add_test(ninfer_qwen4_exp_steering_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_steering_real.cpp"
  STANDALONE
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_qwen4_exp_steering_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT and NINFER_TEST_FLASH_NEXT_LORA, a
# PEFT adapter directory for the model): LoRA adapters (--lora NAME=DIR) through the Engine. A zero
# adapter is bitwise the base model; the real one changes the ids, per row and per cache identity,
# and on a long prompt (its default --max-context 16384 runs those checks).
ninfer_add_test(ninfer_qwen4_exp_lora_real_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_qwen4_exp_lora_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Two GPUs, real artifact: the misses on a second GPU (--peer-device) through the Engine. MTP verifications with the
# CPU miss service and with the peer, then plain decode rounds on the primary alone and with the peer under
# NINFER_PEER_DECODE=1 (one request, then two at once): the same greedy ids and, round by round, the same logits bit
# for bit, the peer serving experts in each case. The verifications also run with serve.sh's mixer options
# (--hc-int8 and the rest) without and with NINFER_L2_PREFETCH_NEXT=1 and =2, bit for bit. NINFER_TEST_PEER_LIBRARY
# names the peer library of the other architecture's build (device 1's). Without NINFER_TEST_QWEN4EXP_ARTIFACT it
# checks the peer service's refusals and ends as skipped; with the artifact, a missing library or second GPU fails it.
ninfer_add_test(ninfer_peer_qwen4_forward_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_peer_forward_real.cpp"
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_ops ninfer_core)
set_tests_properties(ninfer_peer_qwen4_forward_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
# The same test's prefill case (--prefill): a 9,000-token prompt with the peer, without NINFER_PEER_PREFILL=1 and with
# it at NINFER_PEER_PREFILL_RESIDENT 0, 50 and 100, in the two-card serve.sh's prefill arrangement (wide calls lent
# their frames and an expert stream, here of 8,192 columns, the peer's pieces of 1,536, which divide no call): the peer
# computes the wide calls' experts only with the flag (resident pairs only with a share), one layer call hands it
# 4,096 packed columns or more, and each flagged run's prompt logits stay within 40 * 2^-8 of the run without it. Then
# with NINFER_PEER_PREFILL_INTERLEAVE at resident shares 0 and 50: the calls in interleaved halves give the prompt's
# logits, every decode round's logits and the ids of the same halves in sequence, bit for bit. Last, the int8
# tensor-core route of wide Q8_0 calls (NINFER_SM89_WIDE_TC) off and on, with the peer's prefill in halves and without:
# the same logits, rounds and ids, bit for bit. Skipped (77) without NINFER_TEST_QWEN4EXP_ARTIFACT.
ninfer_add_test_variant(ninfer_peer_qwen4_prefill_test ninfer_peer_qwen4_forward_test --prefill)
set_tests_properties(ninfer_peer_qwen4_prefill_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=8192;NINFER_NGRAM_COLD_RAMP=0;NINFER_PEER_PREFILL_PIECE=1536")
# A wide prompt call whose frame lend is refused (--refused-lend) takes the static route, without and with the peer's
# prefill, and costs no expert its record: afterwards the Engine answers as one that refused nothing, bit for bit
# without the peer's prefill (within the prefill bound with it).
ninfer_add_test_variant(ninfer_peer_qwen4_refused_lend_test ninfer_peer_qwen4_forward_test --refused-lend)
set_tests_properties(ninfer_peer_qwen4_refused_lend_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=8192;NINFER_NGRAM_COLD_RAMP=0")
# The same with the lean reserves (NINFER_LEAN_RESERVES=1): RAM slots for the wide lend sized at 96 KiB a column plus
# 64 frames and 5 spares a layer. The refused and the granted lends give the same answers as before.
ninfer_add_test_variant(ninfer_peer_qwen4_refused_lend_lean_test ninfer_peer_qwen4_forward_test --refused-lend)
set_tests_properties(ninfer_peer_qwen4_refused_lend_lean_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=8192;NINFER_NGRAM_COLD_RAMP=0;NINFER_LEAN_RESERVES=1")
# The peer leg's bench (--bench): a 17,000-token prompt, then a 33,000-token one, with NINFER_PEER_PREFILL=1 in
# serve.sh's calls of 16,384 columns, on a 12 GiB expert cache, at resident shares 0, 50 and 100; its figures are the
# request lines' peer prefill clauses in the log. The second runs the same in interleaved halves
# (NINFER_PEER_PREFILL_INTERLEAVE=1). The n-gram table is mapped (NINFER_NGRAM_MAPPED=1, the page cache serves its
# rows), as the two-card server reads it. Skipped (77) without NINFER_TEST_QWEN4EXP_ARTIFACT.
ninfer_add_test_variant(ninfer_peer_qwen4_prefill_bench_test ninfer_peer_qwen4_forward_test --bench)
set_tests_properties(ninfer_peer_qwen4_prefill_bench_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=16384;NINFER_NGRAM_COLD_RAMP=0;NINFER_NGRAM_MAPPED=1")
ninfer_add_test_variant(ninfer_peer_qwen4_prefill_interleave_bench_test ninfer_peer_qwen4_forward_test --bench)
set_tests_properties(ninfer_peer_qwen4_prefill_interleave_bench_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=16384;NINFER_NGRAM_COLD_RAMP=0;NINFER_NGRAM_MAPPED=1;NINFER_PEER_PREFILL_INTERLEAVE=1")
# The same two benches with the sm_89 card's wide Q8_0 experts on the int8 tensor-core route (NINFER_SM89_WIDE_TC=1).
ninfer_add_test_variant(ninfer_peer_qwen4_prefill_tc_bench_test ninfer_peer_qwen4_forward_test --bench)
set_tests_properties(ninfer_peer_qwen4_prefill_tc_bench_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=16384;NINFER_NGRAM_COLD_RAMP=0;NINFER_NGRAM_MAPPED=1;NINFER_SM89_WIDE_TC=1")
ninfer_add_test_variant(ninfer_peer_qwen4_prefill_interleave_tc_bench_test ninfer_peer_qwen4_forward_test --bench)
set_tests_properties(ninfer_peer_qwen4_prefill_interleave_tc_bench_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600
  ENVIRONMENT "CUDA_MODULE_LOADING=EAGER;NINFER_PARTIAL_ELASTIC_KV=1;NINFER_PARTIAL_WIDE_LEND=1;NINFER_WIDE_CHUNK=16384;NINFER_NGRAM_COLD_RAMP=0;NINFER_NGRAM_MAPPED=1;NINFER_PEER_PREFILL_INTERLEAVE=1;NINFER_SM89_WIDE_TC=1")