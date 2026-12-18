# Which tests exercise what runs in service, labelled `servizio`: `ctest -L servizio` is the gate before a tag, the
# whole suite stays as it is (every test keeps its cpu/gpu label and runs without -L).
#
# In service: deploy/v100-4090-qwen4/serve.sh, arrangement B, profile one-session. The RTX 4090 is the primary
# (ninfer-serve, sm_89), the V100 the peer (libninfer_peer_experts.so, sm_70); Qwen4-35B-A3B Swift Q8_0 (qwen4_exp,
# its linears GGML Q8_0 blocks, the MTP drafter's BF16), MTP and n-gram copy drafts, --cpu-verify-misses, partial RAM
# residency, the elastic KV pool and the wide lend, the mapped n-gram table, serve.sh's own defaults and server flags
# (scripts/profiles/qwen4-35b-a3b-tuned.json among them), and NINFER_PEER_PREFILL=1 with INTERLEAVE=1, PIECE=8192 and
# NINFER_SM89_WIDE_TC=1. Then the HTTP server (OpenAI and Anthropic, tools, streaming), the Engine and its scheduler,
# the context cache, the logging, and the core and ops code those reach.
#
# A test is `servizio` unless it is listed below with the reason it is not, so a new test is in the gate until someone
# shows it is not on that path: a wrong exclusion costs more than a slower gate. Listed here: tests of other models
# (Qwen3.5/3.6 Programs, DeepSeek-V4, Inkling-2, DFlash2), of formats Swift Q8_0 does not use, of arrangement A only
# (the V100 as primary: the NINFER_SM70_* routes), of options and switches that stay off in service, of the CLI, the
# router and the tools, and the benches that measure rather than check. The Qwen3.5 frontend, tokenizer, tool grammar
# and n-gram proposer are qwen4_exp's own (it reuses them), so their tests are in.
set(NINFER_NOT_SERVICE_TESTS
  # core: features no service path reaches
  ninfer_multi_gpu_test                     # pipeline stages (stage plan, stage link): Qwen3.5 only, the peer is not a stage
  ninfer_host_flag_wait_test                # --ngram-flag-wait, off
  ninfer_evictable_kv_pool_test             # Qwen3.5's evictable KV pool; qwen4_exp's elastic KV grows from expert frames
  ninfer_host_context_arena_test            # Qwen3.5's Host context arena; qwen4_exp has its own context cache
  ninfer_host_arena_model_test              # Qwen3.5's Host arena model
  ninfer_chunked_reservation_test           # Qwen3.5's Host arena reservations
  ninfer_expert_tier_plan_test              # header no product code includes
  ninfer_expert_extents_test                # core code no product code includes
  ninfer_device_sync_blocking_test          # NINFER_CUDA_SYNC=blocking; the service runs the default (spin)
  ninfer_device_sync_yield_test             # NINFER_CUDA_SYNC=yield, not set
  ninfer_device_sync_auto_test              # NINFER_CUDA_SYNC=auto, not set
  ninfer_device_sync_invalid_test           # NINFER_CUDA_SYNC=invalid, a refusal at startup
  # runtime, product and serve
  ninfer_numeric_tripwire_host_test         # --numeric-tripwire, which qwen4_exp refuses
  ninfer_dsv4_engine_plan_test              # DeepSeek-V4
  ninfer_inkling2_prefill_plan_test         # Inkling-2
  ninfer_inkling2_prefix_pool_test          # Inkling-2
  ninfer_inkling2_constraint_test           # Inkling-2
  ninfer_vcc_projector_test                 # lossy prefill's compaction, off
  ninfer_summary_strategy_test              # lossy prefill's summary strategy, off
  ninfer_media_decode_test                  # images: no vision in service
  ninfer_prompt_input_test                  # the CLI's prompt input
  ninfer_perplexity_evaluation_test         # ninfer-perplexity
  ninfer_cli_options_test                   # the CLI (ninfer), not the server
  ninfer_model_registry_test                # router mode (--models-dir / presets), not one model
  ninfer_router_server_test                 # router mode
  ninfer_s3_object_store_test               # the S3 context store, not configured
  # tools, benches and their fixtures
  ninfer_bench_support_test
  ninfer_bench_fixtures_test
  ninfer_context_cost_measure_test
  ninfer_prefill_stall_probe_test
  ninfer_prefill_time_model_test
  ninfer_prefill_depth_sweep_test
  ninfer_lossy_prefill_sweep_test
  ninfer_host_arena_replay_test
  ninfer_perf_model_test
  ninfer_kernel_bandwidth_test
  ninfer_flash_next_perf_model_test
  ninfer_dsv4_perf_model_test
  ninfer_vast_power_guard_test
  ninfer_bench_rows_check_test
  ninfer_serve_soak_test                    # the soak harness against a fake server
  ninfer_stderr_logging_check_test          # the ratchet tool's own self-test
  ninfer_greedy_identity_test
  ninfer_interleaved_ab_test
  ninfer_basalt_gpu_verify_test
  # Qwen3.5 / Qwen3.6 Programs (qwen4_exp shares their frontend, not their Programs)
  ninfer_qwen3_5_loading_real_test
  ninfer_qwen3_5_loading_test
  ninfer_qwen3_5_dsv4_tokenizer_test        # DeepSeek-V4's tokenizer
  ninfer_qwen3_5_inkling2_tokenizer_test    # Inkling-2's tokenizer
  ninfer_qwen3_5_graft_loader_test          # grafts and control vectors (--graft), off
  ninfer_qwen3_5_lora_loader_test           # LoRA, off
  ninfer_qwen3_5_control_vector_test        # control vectors, off
  ninfer_qwen3_5_value_centring_test        # --kv-value-means, Qwen3.5
  ninfer_qwen3_5_state_image_test           # Qwen3.5's StateImage; qwen4_exp has its own checkpoint image
  ninfer_qwen3_5_state_image_layout_test
  ninfer_qwen3_5_context_store_test
  ninfer_qwen3_5_native_transactions_test
  ninfer_qwen3_5_native_transactions_mtp_test
  ninfer_qwen3_5_native_transactions_dflash2_test
  ninfer_qwen3_5_pause_fit_real_test
  ninfer_qwen3_5_admission_fit_real_test
  ninfer_qwen3_5_prefix_real_test
  ninfer_qwen3_5_context_store_real_test
  ninfer_qwen3_5_preemption_real_test
  ninfer_qwen3_5_recovery_real_test
  ninfer_qwen3_5_grammar_real_test
  ninfer_qwen3_5_tools_real_test
  ninfer_qwen3_5_score_real_test
  ninfer_qwen3_5_vision_workspace_test
  ninfer_qwen3_5_vision_overlay_real_test
  ninfer_qwen3_5_dflash2_real_test
  ninfer_qwen3_5_adaptive_draft_real_test
  ninfer_qwen3_5_adaptive_draft_eager_real_test
  ninfer_qwen3_5_mtp_batch_window_real_test
  ninfer_qwen3_5_mtp_batch_window_eager_real_test
  ninfer_qwen3_5_wide_batch_real_test
  ninfer_qwen3_5_ngram_real_test
  ninfer_qwen3_5_logprobs_real_test
  ninfer_qwen3_5_dflash_prefill_real_test
  ninfer_qwen3_5_moe_real_test
  ninfer_qwen3_5_dflash_real_test
  ninfer_qwen3_5_context_rows_real_test
  ninfer_qwen3_5_graft_real_test
  ninfer_qwen3_5_lora_real_test
  ninfer_qwen3_5_prefill_batch_real_test
  ninfer_qwen3_5_control_vector_real_test
  ninfer_qwen3_5_value_centring_real_test
  ninfer_qwen3_5_stages_real_test
  ninfer_qwen3_5_suspend_real_test
  ninfer_qwen3_5_visual_scatter_test
  ninfer_qwen3_5_context_store_dflash2_real_test
  ninfer_qwen3_5_context_store_ngram_real_test
  ninfer_qwen3_5_agent_continuation_real_test
  ninfer_qwen3_5_lossy_prefill_real_test
  ninfer_qwen3_5_lossy_summary_real_test
  ninfer_qwen3_5_dflash2_after_lossy_real_test
  ninfer_qwen3_5_mtp_after_lossy_real_test
  ninfer_qwen3_5_scout_a4_kept_overlap_real_test
  ninfer_qwen3_5_mtp_graph_profiles_test
  ninfer_qwen3_5_speculative_round_shapes_test
  ninfer_qwen3_5_mlp_a8_decode_test
  ninfer_qwen3_5_scout_a4_wiring_test
  ninfer_qwen3_5_lossy_selection_test
  ninfer_qwen3_5_lossy_gap_map_test
  ninfer_qwen3_5_lossy_scout_plan_test
  ninfer_qwen3_5_lossy_flow_test
  ninfer_qwen3_5_lossy_exact_end_test       # lossy prefill's M rule, off
  ninfer_qwen3_5_text_positions_test
  ninfer_qwen3_5_overlay_staging_test       # vision
  ninfer_qwen3_5_draft_window_policy_test
  ninfer_qwen3_5_context_rows_test          # --draft-context-rows, Qwen3.5
  ninfer_qwen3_5_prefill_state_cuts_test
  # qwen4_exp: options and switches off in service
  ninfer_qwen4_exp_dflash2_history_test     # the DFlash2 drafter; the service drafts with MTP
  ninfer_qwen4_exp_vision_real_test         # vision
  ninfer_qwen4_exp_vision_engine_real_test  # vision
  ninfer_qwen4_exp_lanes_real_test          # two lanes; one-session runs --max-concurrency 1
  ninfer_qwen4_exp_moe_gate_up_registers_test   # --moe-gate-up-registers, off
  ninfer_qwen4_exp_prefill_cpu_share_test   # --prefill-cpu-share, off
  ninfer_qwen4_exp_ngram_flag_wait_test     # --ngram-flag-wait, off
  ninfer_qwen4_exp_ngram_flag_wait_mtp_test # --ngram-flag-wait, off
  ninfer_qwen4_exp_ngram_row_cache_test     # NINFER_NGRAM_ROW_CACHE=1, off
  ninfer_qwen4_exp_ngram_row_cache_lean_test    # NINFER_NGRAM_ROW_CACHE, NINFER_LEAN_RESERVES, NINFER_NGRAM_WARM, off
  ninfer_qwen4_exp_steering_test            # --graft steering, off
  ninfer_qwen4_exp_lora_test                # --lora, off
  ninfer_qwen4_exp_steering_real_test
  ninfer_qwen4_exp_lora_real_test
  ninfer_peer_qwen4_refused_lend_lean_test  # NINFER_LEAN_RESERVES=1, off
  ninfer_peer_qwen4_prefill_bench_test      # a bench: its figures are in the log
  ninfer_peer_qwen4_prefill_interleave_bench_test
  ninfer_peer_qwen4_prefill_tc_bench_test
  ninfer_peer_qwen4_prefill_interleave_tc_bench_test
  # DeepSeek-V4
  ninfer_dsv4_load_test
  ninfer_dsv4_attention_block_test
  ninfer_dsv4_ffn_block_test
  ninfer_dsv4_forward_test
  ninfer_dsv4_engram_test
  ninfer_dsv4_engine_real_test
  ninfer_dsv4_frontend_real_test
  ninfer_dsv4_expert_tiers_test
  ninfer_dsv4_expert_trace_replay_test
  ninfer_dsv4_expert_trace_record
  ninfer_dsv4_prefix_reuse_test
  ninfer_dsv4_ffn_layer_test
  ninfer_dsv4_attention_layer_test
  ninfer_offloaded_moe_dsv4_test            # experts at DeepSeek-V4's shape, K-quant records
  ninfer_hc_sinkhorn_test
  ninfer_moe_route_sqrt_softplus_test
  ninfer_gathered_sink_attention_test
  ninfer_rope_pairs_test
  ninfer_softmax_pool_test
  ninfer_position_selection_test
  ninfer_moe_mix_test
  ninfer_engram_gate_inject_test
  ninfer_attention_rows_test
  # Inkling-2
  ninfer_inkling2_golden_test
  ninfer_inkling2_dspark_test
  ninfer_inkling2_vision_test
  ninfer_inkling2_frontend_test
  ninfer_inkling2_engine_test
  ninfer_inkling2_engine_dspark_test
  ninfer_inkling2_batch_test
  ninfer_inkling2_engine_dspark_sampled_test
  ninfer_inkling2_adapters_test
  ninfer_inkling2_engine_batch_test
  ninfer_inkling2_lowbit_kv_test
  ninfer_inkling2_engine_constraints_test
  ninfer_inkling2_lora_loader_test
  ninfer_inkling2_lora_loader_device_test
  ninfer_inkling2_kv_pool_test
  ninfer_inkling2_reasoning_loop_test
  ninfer_inkling2_reference_test
  ninfer_inkling2_fp32_ops_test
  ninfer_inkling2_kv_pages_test
  ninfer_dspark_fp32_ops_test
  ninfer_vit_fp32_ops_test
  ninfer_inkling2_adapters_ops_test
  # ops only the Qwen3.5 Programs call
  ninfer_add_bias_test
  ninfer_gelu_test
  ninfer_hadamard_transform_test
  ninfer_hadamard_overlap_test
  ninfer_residual_add_test
  ninfer_sigmoid_gated_add_test
  ninfer_rmsnorm_pack_tail_test
  ninfer_layer_norm_test
  ninfer_gdn_gating_proj_test
  ninfer_vision_pos_embed_test
  ninfer_scalar_test
  ninfer_prepare_ragged_prefix_test
  ninfer_target_logprobs_test
  ninfer_top_logprobs_test
  ninfer_position_test
  ninfer_attention_key_mass_test
  ninfer_candidate_selector_test
  ninfer_softmax_attention_test             # qwen4_exp's attention is QSA
  ninfer_softmax_attention_nvfp4_test
  ninfer_softmax_attention_k8v4_test
  ninfer_softmax_attention_dflash2_test
  ninfer_softmax_attention_int8_prompt_test
  ninfer_sliding_window_attention_test
  ninfer_rmsnorm_rope_test
  ninfer_context_kv_materialize_test
  ninfer_prepare_masked_block_test
  ninfer_sparse_moe_test                    # SparseMoe; qwen4_exp's experts are offloaded_sparse_moe
  ninfer_sparse_moe_route_network_test      # SparseMoe's routing sort
  ninfer_mtp_pack_test
  ninfer_mtp_round_test
  ninfer_attn_input_proj_test
  ninfer_gdn_input_proj_test
  ninfer_scout_a4_input_proj_test
  ninfer_gdn_input_small_t_test
  ninfer_attn_input_small_t_test
  ninfer_dynamic_grouped_conv_prepare_test
  ninfer_linear_dynamic_grouped_conv_add_test
  ninfer_gdn_input_proj_conv_snapshot_test
  ninfer_gdn_input_proj_conv_record_test
  ninfer_linear_topk_test
  ninfer_linear_rows_test                   # --draft-context-rows, Qwen3.5
  # ops of no model in service, or off in service
  ninfer_l2norm_test                        # no product code calls it
  ninfer_kimi_delta_attention_test          # no product code calls it
  ninfer_lora_test                          # LoRA, off
  ninfer_direction_project_test             # steering and LoRA, off
  ninfer_numeric_tripwire_test              # --numeric-tripwire, refused by qwen4_exp
  ninfer_requantize_test                    # the IQ4_XS draft head (mtp_draft_head_iq4), off
  ninfer_gdn_state_fp16_test                # --gdn-state-fp16, refused by qwen4_exp
  ninfer_gdn_state_fp16_chunked_test
  ninfer_vocabulary_transcode_test          # --lm-head-q4/q6, --embedding-q4, refused by qwen4_exp
  ninfer_ggml_mma_emulation_test            # --ggml-decode-mma, off
  ninfer_kv_cache_append_nvfp4_test         # NVFP4 KV; the service's is int8
  ninfer_kv_cache_append_k8v4_test          # rk8v4 KV
  ninfer_expert_gemm_ceiling_test           # a bench: figures, it checks that each ran
  # linear formats Swift Q8_0 does not use (its linears are GGML blocks, the drafter's BF16)
  ninfer_linear_q4_a16_test
  ninfer_linear_q5_a16_test
  ninfer_linear_q6_a16_test
  ninfer_linear_q8_a16_test                 # NInfer's row-split Q8 group format, not GGML Q8_0
  ninfer_linear_t2_a16_test
  ninfer_linear_t2_a8_test
  ninfer_linear_nvfp4_a16_test
  ninfer_linear_nvfp4_a4_test
  ninfer_linear_fp8_a16_test
  ninfer_linear_fp8_a8_test
  ninfer_a4_g64_reference_test
  ninfer_q4_a4_linear_test
  ninfer_fp_codecs_sm70_test                # FP8 / NVFP4 decodes
  ninfer_linear_add_q4_a16_test
  ninfer_linear_add_q5_a16_test
  ninfer_linear_add_q5_small_t_test
  ninfer_linear_add_bf16_a16_test           # linear_add: Qwen3.5 only
  ninfer_linear_add_q8_a16_test
  ninfer_linear_add_nvfp4_test
  ninfer_linear_add_fp8_test
  ninfer_linear_pair_q8_a16_test            # the row-split Q8 pair; the GGML pair is in ninfer_linear_ggml_test
  ninfer_linear_swiglu_q4_a16_test          # linear_swiglu: Qwen3.5 only
  ninfer_linear_swiglu_q8_a16_test
  ninfer_linear_swiglu_nvfp4_test
  ninfer_linear_swiglu_fp8_test
  ninfer_linear_swiglu_q4_a8int_test
  ninfer_linear_swiglu_q4a8_int_test
  ninfer_w4_cublas_prefill_test
)
if(UNIX)
  list(APPEND NINFER_NOT_SERVICE_TESTS ninfer_vast_up_test)
endif()
if(NOT WIN32)
  list(APPEND NINFER_NOT_SERVICE_TESTS ninfer_device_sync_empty_test)   # NINFER_CUDA_SYNC empty, a refusal
endif()
# sm_70 builds: the V100 as primary (arrangement A) and formats or switches the service does not use. The emulation and
# route tests stay in: the peer's kernels are sm_70 code.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  list(APPEND NINFER_NOT_SERVICE_TESTS
    ninfer_hyper_connection_tensor_cores_test
    ninfer_hyper_connection_tensor_cores_composed_test
    ninfer_qsa_tensor_cores_test
    ninfer_linear_q4_a16_tensor_cores_test
    ninfer_linear_q5_a16_tensor_cores_test
    ninfer_linear_q6_a16_tensor_cores_test
    ninfer_linear_q8_a16_tensor_cores_test
    ninfer_linear_q4_a16_stream_a8_test
    ninfer_linear_q5_a16_stream_a8_test
    ninfer_linear_q6_a16_stream_a8_test
    ninfer_linear_nvfp4_a16_stream_a8_test
    ninfer_linear_add_q5_a16_test_hmma
    ninfer_linear_add_q5_small_t_test_hmma
    ninfer_linear_add_q4_a16_test_stream_a8
    ninfer_linear_add_q5_a16_test_stream_a8
    ninfer_linear_add_nvfp4_test_stream_a8
    ninfer_linear_swiglu_q4_a16_stream_a8_test
    ninfer_linear_swiglu_nvfp4_stream_a8_test
    ninfer_linear_topk_draft_a8_test
    ninfer_linear_dynamic_grouped_conv_add_draft_a8_test
    ninfer_linear_swiglu_q8_a16_draft_a8_test
    ninfer_attn_input_proj_draft_a8_test
    ninfer_attn_input_proj_test_stream_a8
    ninfer_gdn_input_proj_test_stream_a8
    ninfer_gdn_input_proj_conv_snapshot_test_stream_a8
    ninfer_gdn_input_proj_conv_record_test_stream_a8)
endif()

get_property(ninfer_all_tests DIRECTORY PROPERTY TESTS)
# Registered only where NumPy imports (BenchSupportTests.cmake).
if("ninfer_dsv4_tools_test" IN_LIST ninfer_all_tests)
  list(APPEND NINFER_NOT_SERVICE_TESTS ninfer_dsv4_tools_test)
endif()
foreach(test IN LISTS NINFER_NOT_SERVICE_TESTS)
  # A stale name must not silently put nothing out of the gate.
  if(NOT test IN_LIST ninfer_all_tests)
    message(FATAL_ERROR "NINFER_NOT_SERVICE_TESTS names ${test}, which is not a registered test")
  endif()
endforeach()

foreach(test IN LISTS ninfer_all_tests)
  # A host-only tree registers every test but builds only its own: the label goes on those alone.
  if(test IN_LIST NINFER_NOT_SERVICE_TESTS OR (NINFER_HOST_ONLY AND NOT test IN_LIST NINFER_HOST_ONLY_TESTS))
    continue()
  endif()
  set_property(TEST ${test} APPEND PROPERTY LABELS servizio)
endforeach()
