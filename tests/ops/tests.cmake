set(ninfer_op_tests
  add_bias
  gelu
  hadamard_transform
  hadamard_overlap
  silu_mul
  residual_add
  direction_project
  lora
  sigmoid_mul
  sigmoid_gated_add
  rmsnorm
  rmsnorm_pack_tail
  gated_rmsnorm
  l2norm
  gated_delta_net
  kimi_delta_attention
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  argmax_probability
  gdn_gating
  gdn_gating_proj
  rope
  vision_pos_embed
  sampling
  scalar
  cast
  numeric_tripwire
  prepare_ragged_prefix
  scatter
  scatter_bf16_batch
  target_logprobs
  top_logprobs
  position)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninfer_ops)
endforeach()

# Host-only: the exact GGML block decoder against ggml's own golden outputs. It is the oracle GGML
# Ops are qualified against, so it is checked here independently of any kernel.
ninfer_add_op_test(ninfer_ggml_blocks_decode_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_blocks_decode.cpp"
  LIBRARIES ninfer_core)

# Host-only: Inkling-2's FP64 op oracles (inkling2_reference.h) against the NumPy reference's golden vectors.
ninfer_add_op_test(ninfer_inkling2_reference_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/inkling2_reference_test.cpp"
  LIBRARIES ninfer::json)

# Host-only: the GGML linear registry against the dense tensors, heads and two-projection pairs of
# the Qwen3.8-Flash-Next GGUF packs (a table in the test mirrors their tensor allocations).
ninfer_add_op_test(ninfer_ggml_linear_registry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_linear_registry.cpp"
  LIBRARIES ninfer_core)

# Host-only: the GGML linears' affine Q4_K/Q5_K arithmetic (ggml_linear_emulation.h, both routes)
# against ggml's decode and an FP64 oracle at every registered Q4_K/Q5_K problem.
ninfer_add_op_test(ninfer_ggml_linear_affine_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_linear_affine.cpp"
  LIBRARIES ninfer_core)

# Host-only: the GGML linears' int8 tensor-core decode route (LinearPolicy::AllowA8GgmlDecodeMma,
# ggml_mma_emulation.h) against ggml's decode and an FP64 oracle at every registered problem, its
# tile order against the row order at T = 1..8, and the int32 range of its MMA sums.
ninfer_add_op_test(ninfer_ggml_mma_emulation_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_mma_emulation.cpp"
  LIBRARIES ninfer_core)

# Host-only: NINFER_NO_COOPERATIVE_KERNELS, the opt-out of cooperative (grid-sync) schedules for
# profiling under nsys on sm_70 (ops/common/cooperative_kernels.h).
ninfer_add_op_test(ninfer_cooperative_kernels_env_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cooperative_kernels_env.cpp"
  LIBRARIES ninfer_core)

# Host-only: the GatedDeltaNet head map in the FP64 oracle. The tiled map (value head h reads key
# head h % Hqk, Qwen3.8-Flash-Next) on 16 q/k heads equals, bit for bit, the blocked map on q/k
# tiled to one head per value head.
ninfer_add_op_test(ninfer_gdn_head_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_head_map.cpp"
  LIBRARIES ninfer_core)

# offloaded_sparse_moe over GGML expert records. The CPU test needs no GPU: the canonical A8 cast,
# the exact sub-block decode, the FP64 expert oracle, AVX2 = scalar and the worker team. The layer
# test runs routing, dispatch, every record placement, the CPU miss channel and the combine on the
# GPU against the CPU engine (bit for bit) and FP64; with NINFER_TEST_ARTIFACT it repeats the check
# on the real expert banks of a qwen4exp artifact.
ninfer_add_op_test(ninfer_offloaded_moe_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_cpu.cpp"
  LIBRARIES ninfer_ops)
# Host-only: offloaded_moe::plan_dispatch, the exact dispatch (counts, offsets, jobs ascending,
# entries ascending within each expert) that moe_route_dispatch's one-launch route writes for a
# decode-width call, and the oracle the layer test checks it against.
ninfer_add_op_test(ninfer_moe_dispatch_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_dispatch_plan.cpp"
  LIBRARIES ninfer_core)
# Host-only: offloaded_moe::select_cpu_jobs, the experts a call with a CPU channel hands the CPU
# miss service (the fewest-column misses first, the divisor's share left on the GPU), and the oracle
# the layer test checks the published request against; and the prefill share's cpu_share_take and
# select_prefill_cpu_jobs (cpu_share.h), the oracle of the wide test's prefill_cpu_share.
ninfer_add_op_test(ninfer_moe_cpu_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_cpu_selection.cpp"
  LIBRARIES ninfer_core)
ninfer_add_op_test(ninfer_offloaded_moe_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_layer.cu"
  LIBRARIES ninfer_ops ninfer_artifact)
# moe_experts_narrow at DeepSeek-V4.1-Flash's [5120, 2304]: the eight K-quant record pairs against FP64 and
# bit for bit between placements, plus the refusals.
ninfer_add_op_test(ninfer_offloaded_moe_dsv4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_dsv4.cu"
  LIBRARIES ninfer_ops)
# The routed experts at Qwen4-35B-A3B's [256, 2048, 512] top-8 (moe_experts hands a 2048-wide call to the narrow
# route of that shape): every Qwen record format against FP64 and bit for bit between placements and entries,
# routing and the combine at k = 8, plus the refusals.
ninfer_add_op_test(ninfer_offloaded_moe_qwen4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_qwen4.cu"
  LIBRARIES ninfer_ops)
# The wide expert route (experts with more than 8 columns in a call): bit for bit against the CPU
# engine at T in {9, 64, 65, 2048, 4096} in every placement, FP64 on a sample of entries, and with
# NINFER_TEST_ARTIFACT the real expert banks.
ninfer_add_op_test(ninfer_offloaded_moe_wide_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_wide.cu"
  LIBRARIES ninfer_ops ninfer_artifact)
# libninfer_peer_experts.so of this build, opened with dlopen on device 0, against the CPU miss service bit for
# bit: the real records of three layers with NINFER_TEST_QWEN4EXP_ARTIFACT, random ones without (it never skips).
if(TARGET ninfer_peer_experts)
  ninfer_add_op_test(ninfer_peer_experts_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_peer_experts.cu"
    LIBRARIES ninfer_ops ninfer_artifact ${CMAKE_DL_LIBS}
    TEST_ARGS "$<TARGET_FILE:ninfer_peer_experts>")
  add_dependencies(ninfer_peer_experts_test ninfer_peer_experts)
  # --bench: the narrow call's time on device 0 against the records' bytes at 900 GB/s, at 1 to 16 resident Q8_0
  # experts of 1, 4 and 8 columns (a decode round hands the peer about 8 of 3 to 5), with the library's narrow switches
  # (each set bit for bit against the run without them) and its stage split; then, with NINFER_TEST_PEER_LIBRARY and a
  # second device, the calls' legs through PeerMissService, answered by the host and by the peer's own kernels
  # (NINFER_PEER_ARMED), bit for bit against the bench; and the primary's whole narrow call on device 0 with its misses
  # on the peer (plan, own work, wait and leg on its clock), bit for bit against every expert held, and its resident
  # experts alone against their floor. The figures are in the log.
  ninfer_add_test_variant(ninfer_peer_experts_bench_test ninfer_peer_experts_test "$<TARGET_FILE:ninfer_peer_experts>" --bench)
  # Its wide entry (NINFER_PEER_PREFILL) on device 0: the sums bit for bit against the CPU engine's canonical sum, or
  # within the FP64 criterion of sm_70's tensor-core pieces; pieces, callbacks, a version 1 caller and the refusals.
  ninfer_add_op_test(ninfer_peer_wide_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_peer_wide.cu"
    LIBRARIES ninfer_ops ${CMAKE_DL_LIBS}
    TEST_ARGS "$<TARGET_FILE:ninfer_peer_experts>")
  add_dependencies(ninfer_peer_wide_test ninfer_peer_experts)
endif()
# The primary's side of a wide call's peer share (moe_peer_split, moe_peer_place) against a host oracle, bit for bit.
ninfer_add_op_test(ninfer_moe_peer_split_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_peer_split.cu"
  LIBRARIES ninfer_ops)
# Two GPUs: a wide layer call split between the primary and the peer through PeerMissService's wide entry (the other
# build's library, NINFER_TEST_PEER_LIBRARY), against the call with every expert on the primary. With one GPU or
# without the library it has nothing to test (77).
ninfer_add_op_test(ninfer_peer_prefill_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_peer_prefill.cu"
  LIBRARIES ninfer_ops)
# Copies from a second GPU to the first, as an expert bank on a peer card would make them: the bytes arrive, and the
# rate in expert-sized pieces beside a pinned host copy. With one GPU it has nothing to test.
ninfer_add_op_test(ninfer_peer_copy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_peer_copy.cu"
  LIBRARIES ninfer_ops)
set_tests_properties(ninfer_peer_copy_test PROPERTIES SKIP_RETURN_CODE 77)
# The int8 tensor-core route of wide Q8_0 calls at Qwen4-35B-A3B's shape (NINFER_SM89_WIDE_TC=1) against the narrow
# route, bit for bit: even calls of 1 to 1,024 columns an expert, uneven ones with empty and narrow experts beside
# wide ones, and staged records. Skipped (77) on sm_70 builds, which have no such route.
ninfer_add_op_test(ninfer_moe_wide_q8_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_wide_q8.cu"
  LIBRARIES ninfer_ops)
set_tests_properties(ninfer_moe_wide_q8_test PROPERTIES SKIP_RETURN_CODE 77)
# The wide expert shape's ceiling on device 0 (Qwen4-35B-A3B's Q8_0 experts, 256 of them, 64 to 1,024 columns each):
# today's route against dequantising the records and cuBLAS FP16 and int8 GEMMs of the same shapes. Figures printed;
# it checks that each ran.
ninfer_add_op_test(ninfer_expert_gemm_ceiling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_gemm_ceiling.cu"
  LIBRARIES ninfer_ops CUDA::cublas)
set_tests_properties(ninfer_expert_gemm_ceiling_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_linear_topk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_topk.cu"
  LIBRARIES ninfer_ops)
# The draft head's context rows (--draft-context-rows): selected head rows by id against the FP64
# oracle in every head format, and their argmax and top-sixteen merges against dense references.
ninfer_add_op_test(ninfer_linear_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_rows.cpp"
  LIBRARIES ninfer_ops)

# Qwen3.8-Flash-Next (qwen4exp) Ops ported from Infernix: hyper-connection mixers, the PLE
# injection (with its IQ4_NL row decode), FP32 projections (BF16 router, IQ4_XS head) and row
# splits / column gathers.
ninfer_add_op_test(ninfer_hyper_connection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hyper_connection.cpp"
  LIBRARIES ninfer_linear_test_support)
# sm_70: the same cases with NINFER_SM70_TENSOR_CORES=1, where the BF16 mix calls of more than 16 columns take the
# FP16 tensor-core mixer (hyper_connection_mix_sm70.cu), and again with that mixer off (NINFER_SM70_HC_MIX=0: the
# composed route on the tensor cores). Separate processes: both switches are read once.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_test_variant(ninfer_hyper_connection_tensor_cores_test ninfer_hyper_connection_test)
  set_tests_properties(ninfer_hyper_connection_tensor_cores_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=1" SKIP_RETURN_CODE 77)
  ninfer_add_test_variant(ninfer_hyper_connection_tensor_cores_composed_test ninfer_hyper_connection_test)
  set_tests_properties(ninfer_hyper_connection_tensor_cores_composed_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=1;NINFER_SM70_HC_MIX=0" SKIP_RETURN_CODE 77)
endif()
# DeepSeek-V4's hyper-connections (Sinkhorn-mixed streams) against FP64 oracles of the formulas.
ninfer_add_op_test(ninfer_hc_sinkhorn_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hc_sinkhorn.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's router (sqrt-softplus scores, biased selection, unbiased weights) against an FP64 oracle.
ninfer_add_op_test(ninfer_moe_route_sqrt_softplus_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_route_sqrt_softplus.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's attention (one shared KV head, per-query row lists, a sink in the denominator) against an FP64 oracle.
ninfer_add_op_test(ninfer_gathered_sink_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gathered_sink_attention.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's rotary embedding (adjacent pairs, tail of the head, table frequencies, inverse) against an FP64 oracle.
ninfer_add_op_test(ninfer_rope_pairs_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_pairs.cpp"
  LIBRARIES ninfer_ops)
# The pooling step of DeepSeek-V4's KV compressor (channelwise softmax over groups of tokens) against an FP64 oracle.
ninfer_add_op_test(ninfer_softmax_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_softmax_pool.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's indexer: relu-weighted head scores and the exact top-k of the reachable positions, against FP64 / exact oracles.
ninfer_add_op_test(ninfer_position_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_position_selection.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's MoE mixing (clamped SwiGLU, weighted slot sum) against FP64 oracles.
ninfer_add_op_test(ninfer_moe_mix_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_mix.cpp"
  LIBRARIES ninfer_ops)
# The MoE half of one real DeepSeek-V4.1-Flash block through the Ops against the NumPy oracle (needs NINFER_DSV4_FFN_FIXTURE).
ninfer_add_op_test(ninfer_dsv4_ffn_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dsv4_ffn_layer.cpp"
  LIBRARIES ninfer_ops)
# One real DeepSeek-V4.1-Flash attention layer through the Ops against the NumPy oracle (needs NINFER_DSV4_LAYER_FIXTURE).
ninfer_add_op_test(ninfer_dsv4_attention_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dsv4_attention_layer.cpp"
  LIBRARIES ninfer_ops)
# Host-only: the int8 hyper-connection codec (--hc-int8): the group rule the quantize kernel runs,
# against exact FP64 checks and an independent re-implementation of Basalt's rule.
ninfer_add_op_test(ninfer_hc_int8_codec_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hc_int8_codec.cpp"
  LIBRARIES ninfer_core)
# Host-only: relaxed drafting's acceptance rule and eligibility (--relaxed-drafting), the rule the
# speculative acceptance kernels run and the host checks the Programs make.
ninfer_add_op_test(ninfer_relaxed_accept_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_relaxed_accept.cpp"
  LIBRARIES ninfer_core)

# DeepSeek-V4's Engram gate and the write of the n-gram value into the hyper-connection streams, against an FP64 oracle.
ninfer_add_op_test(ninfer_engram_gate_inject_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_gate_inject.cpp"
  LIBRARIES ninfer_ops)

foreach(op IN ITEMS ple projection_fp32 projection_q8 requantize rows)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninfer_ops)
endforeach()

# Query-sparse attention: index query, pooled keys, block selection and attention, each against its
# FP64 or exact oracle. `--small` runs the quick subset used under compute-sanitizer.
ninfer_add_op_test(ninfer_qsa_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa.cpp"
  LIBRARIES ninfer_ops)
# sm_70: the same cases with NINFER_SM70_TENSOR_CORES=1, where attention calls of 16 Q heads over 2 KV heads take
# the HMMA kernels (attention_wide_hmma.cu; its prefill-width instance from 256 queries: the three "prefill" cases).
# Without the variable they run the plain wide kernel, so this variant is the only run that reaches them.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_test_variant(ninfer_qsa_tensor_cores_test ninfer_qsa_test)
  set_tests_properties(ninfer_qsa_tensor_cores_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=1" SKIP_RETURN_CODE 77)
endif()
# The same cases with NINFER_QSA_PARALLEL_FILTER=1: the sliced selection route (up to 16 columns over more than 32K
# keys) filtering in every slice CTA (select_sliced.cu).
ninfer_add_test_variant(ninfer_qsa_parallel_filter_test ninfer_qsa_test)
set_tests_properties(ninfer_qsa_parallel_filter_test PROPERTIES
  ENVIRONMENT "NINFER_QSA_PARALLEL_FILTER=1" SKIP_RETURN_CODE 77)
# The decode round's attention stage at 469k on device 0: Qwen4-35B-A3B's ten QSA layers, each Forward::attention's
# op sequence at the model's shapes (Q8_0 projections, the 512K Int8Group64 cache, pooled keys), replayed as graphs
# with ops::stage_clock boundaries after each layer and after each op: today's route, then
# NINFER_QSA_PARALLEL_FILTER=1, whose selections and layer outputs must equal today's bit for bit. The figures are in
# the log (about 6 GB of device memory).
ninfer_add_op_test(ninfer_qsa_decode_bench_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa_decode_bench.cu"
  LIBRARIES ninfer_ops)
# The same with the pooled keys' norms spread over 4 octaves (the selection's work depends on how its scores crowd).
ninfer_add_test_variant(ninfer_qsa_decode_bench_spread_test ninfer_qsa_decode_bench_test)
set_tests_properties(ninfer_qsa_decode_bench_spread_test PROPERTIES
  ENVIRONMENT "NINFER_TEST_QSA_BENCH_KEY_SPREAD=4" SKIP_RETURN_CODE 77)
# The decode round's mix and routing stages on device 0: Qwen4-35B-A3B's forty layers at four columns (the int8 mixers,
# the BF16 router, the fused routing with its A8 cast, the shared expert on a side stream), today's route and
# --hc-fused-read's, replayed as graphs with and without the decode clock's stage marks; every route's outputs must
# equal today's bit for bit. Then a model of the layer's surroundings (GDN and expert reads, the wait for the peer)
# without and with NINFER_L2_PREFETCH_NEXT's prefetch, and a probe of one mixer call cold, warm and prefetched. The
# figures are in the log.
ninfer_add_op_test(ninfer_hc_route_decode_bench_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hc_route_decode_bench.cu"
  LIBRARIES ninfer_ops)
# The same with one layer replayed: its ~13 MB of weights stay in L2 (the stages' time with their weights hot; no
# surroundings model).
ninfer_add_test_variant(ninfer_hc_route_decode_bench_hot_test ninfer_hc_route_decode_bench_test)
set_tests_properties(ninfer_hc_route_decode_bench_hot_test PROPERTIES
  ENVIRONMENT "NINFER_TEST_HC_BENCH_LAYERS=1" SKIP_RETURN_CODE 77)

# Per-key softmax mass summed over query rows and heads (lossy-prefill scout) against FP64.
ninfer_add_op_test(ninfer_attention_key_mass_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attention_key_mass.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_candidate_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_candidate_selector.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_softmax_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/context.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test_variant(ninfer_softmax_attention_nvfp4_test
  ninfer_softmax_attention_test --nvfp4-only)

ninfer_add_test_variant(ninfer_softmax_attention_k8v4_test
  ninfer_softmax_attention_test --k8v4-only)

# Upstream's DFlash2 verification sweep. ~460 s: six storage families (five upstream, plus this
# fork's rk8v4) over every narrow width, batch and base offset, so it gets a timeout well clear of
# the default 1500 s only if the machine is slow -- left at the default here because it finishes in
# under a third of it.
ninfer_add_test_variant(ninfer_softmax_attention_dflash2_test
  ninfer_softmax_attention_test --dflash2-only)
# INT8-family (INT8-G64, rk8v4, rk4v4) FA2 prompt route: full prefill chunks, short launches and
# key splits over 4K-40K histories against the FP64 oracle at sampled query rows. ~530 s with the
# oracle on 12 threads (546 cases; 45-60 min single-threaded). TIMEOUT leaves room for a busy host.
ninfer_add_test_variant(ninfer_softmax_attention_int8_prompt_test
  ninfer_softmax_attention_test --int8-prompt-only)
set_tests_properties(ninfer_softmax_attention_int8_prompt_test PROPERTIES TIMEOUT 1500)

set_tests_properties(
  ninfer_softmax_attention_nvfp4_test
  ninfer_softmax_attention_k8v4_test
  ninfer_softmax_attention_dflash2_test
  ninfer_softmax_attention_int8_prompt_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_kv_cache_append_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_cache_append.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_kv_plane_types_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_plane_types.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_rmsnorm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_context_kv_materialize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_kv_materialize.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test_variant(ninfer_kv_cache_append_nvfp4_test
  ninfer_kv_cache_append_test --nvfp4-only)

ninfer_add_test_variant(ninfer_kv_cache_append_k8v4_test
  ninfer_kv_cache_append_test --k8v4-only)

set_tests_properties(
  ninfer_kv_cache_append_nvfp4_test
  ninfer_kv_cache_append_k8v4_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare_masked_block.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_sparse_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_moe.cpp"
  LIBRARIES ninfer_ops)

# The routing sort on its own, exhaustively. The Op test above covers SparseMoe end to end and
# would not localise a network that mis-sorts a minority of score permutations; this one runs the
# device function over all 8! orderings and all 3^8 tie patterns.
ninfer_add_op_test(ninfer_sparse_moe_route_network_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_moe_route_network.cu"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_pack.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_attn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_proj.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj.cpp"
  LIBRARIES ninfer_ops)

# The lossy scout's int4 routes of the split attention and GDN input projections (ScoutA4Int), bit
# for bit against AllowA8Int (Q5 parts) and q4_a4_linear (Q4 parts).
ninfer_add_op_test(ninfer_scout_a4_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_scout_a4_input_proj.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_small_t_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_small_t.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_attn_input_small_t_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_small_t.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dynamic_grouped_conv_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_grouped_conv_prepare.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_dynamic_grouped_conv_add_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_dynamic_grouped_conv_add.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_snapshot.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_record.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gated_delta_net_replay_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gated_delta_net_replay_record.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_replay_fold_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_replay_fold.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_state_fp16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_state_fp16.cpp"
  LIBRARIES ninfer_ops)

# Width 1 above covers the recurrent (T < 16) launcher only; this width-16 case is the smallest
# call that dispatches into the chunked staging/narrowing path added alongside FP16 state support.
ninfer_add_op_test(ninfer_gdn_state_fp16_chunked_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_state_fp16.cpp"
  LIBRARIES ninfer_ops
  TEST_ARGS 16)

ninfer_add_op_test(ninfer_vocabulary_transcode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vocabulary_transcode.cpp"
  LIBRARIES ninfer_ops ninfer_artifact)

# Pure host resolution -- no device work, so it runs on a machine with no GPU at all.
ninfer_add_op_test(ninfer_route_coverage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_coverage.cpp"
  LIBRARIES ninfer_ops)

# Volta (sm_70) emulation of cp.async / ldmatrix / mma.sync / __reduce_*_sync, against naive
# references. It only exists for a sm_70 build; on every other target the emulation is compiled out.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_op_test(ninfer_volta_emulation_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_volta_emulation.cu"
    LIBRARIES ninfer_ops)
  # The route decisions that keep decode off the emulated mma, and the FA2 plan's shared-memory fit.
  ninfer_add_op_test(ninfer_volta_routes_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_volta_routes.cpp"
    LIBRARIES ninfer_ops)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/tests.cmake")
# DeepSeek-V4's attention row bookkeeping (reachable compressed rows, per-query row lists, candidate blocks) against exact host formulas.
ninfer_add_op_test(ninfer_attention_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attention_rows.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's FP32 Ops (fp32_rows, depth_attention, short_conv, relative_bias_attention, moe_situ) against the
# FP64 oracles of inkling2_reference.h at the model's shapes; stateful Ops over several calls.
ninfer_add_op_test(ninfer_inkling2_fp32_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_fp32_ops.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2's paged global KV (KvPages): every append and attention route over a shuffled page table against the same
# call over a ring holding the same values, bit for bit.
ninfer_add_op_test(ninfer_inkling2_kv_pages_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_kv_pages.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's DSpark drafter FP32 Ops (dspark_fp32.h) against FP64 oracles at the drafter's shapes.
ninfer_add_op_test(ninfer_dspark_fp32_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_fp32_ops.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's vision tower FP32 Ops (vit_fp32.h) against FP64 oracles at the tower's shapes.
ninfer_add_op_test(ninfer_vit_fp32_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vit_fp32_ops.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's adapter Ops (inkling2_adapters.h: the LoRA update and the direction ablation) against FP64.
ninfer_add_op_test(ninfer_inkling2_adapters_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_adapters_ops.cpp"
  LIBRARIES ninfer_ops)

# sm_70: DFlash2's drafter Ops on the int8-activation route (ops/linear/common/draft_a8.h), each
# suite inside a ScopedDraftA8 at the stream_a8 allowance (tests/ops/op_tester.h).
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  foreach(suite linear_topk linear_dynamic_grouped_conv_add linear_swiglu_q8_a16)
    ninfer_add_test_variant(ninfer_${suite}_draft_a8_test ninfer_${suite}_test)
    set_tests_properties(ninfer_${suite}_draft_a8_test PROPERTIES
      ENVIRONMENT "NINFER_TEST_DRAFT_A8=1" SKIP_RETURN_CODE 77)
  endforeach()
  ninfer_add_test_variant(ninfer_attn_input_proj_draft_a8_test
    ninfer_attn_input_proj_test --dflash2-only)
  set_tests_properties(ninfer_attn_input_proj_draft_a8_test PROPERTIES
    ENVIRONMENT "NINFER_TEST_DRAFT_A8=1" SKIP_RETURN_CODE 77)
endif()

# sm_70: the int8-activation streaming GEMV forced on for the NVFP4 projections' decode widths
# (Nvfp4StreamFormat), and every other format these suites run, at the stream_a8 allowance.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  foreach(test ninfer_attn_input_proj_test ninfer_gdn_input_proj_test
               ninfer_gdn_input_proj_conv_snapshot_test ninfer_gdn_input_proj_conv_record_test)
    ninfer_add_test_variant(${test}_stream_a8 ${test})
    set_tests_properties(${test}_stream_a8 PROPERTIES
      ENVIRONMENT "NINFER_STREAM_DP4A=1" SKIP_RETURN_CODE 77)
  endforeach()
endif()
