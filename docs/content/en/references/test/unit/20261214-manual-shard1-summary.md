|                                filepath                                |                                function                                | passed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                                         | tests/ppu/test_gemm_runtime.py                                         |      0 |       1 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_fp8                                |      0 |       1 |        1 |
| tests/test_act_quant.py                                                | test_act_quant_triton                                                  |      0 |       1 |        1 |
| tests/test_argmax.py                                                   | test_argmax_all_nan_full_vocab                                         |      0 |       1 |        1 |
| tests/test_argmax.py                                                   | test_argmax_all_nan_mid_vocab                                          |      0 |       1 |        1 |
| tests/test_argmax.py                                                   | test_argmax_partial_nan_is_in_range                                    |      0 |       1 |        1 |
| tests/test_argmax.py                                                   | test_argmax_small_n_all_nan_is_in_range                                |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_fp16_input_weight_same_shape                     |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_fp16_unaligned_input                             |      0 |       1 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_fp8                                                       |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_slow_path_bounds                                             |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_fast_path_tail                                               |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_strided_input                                                |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_empty_boundaries                                             |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_zero_order_copy                                              |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_large_second_order                                           |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_graph_replay                                                 |      0 |       1 |        1 |
| tests/test_diff.py                                                     | test_diff_launch_boundaries                                            |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8                                                 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_dtypes_tails                                    |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_changing_expert_rows                            |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                      |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes               |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                    |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows        |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                       |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail             |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes              |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings              |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation          |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups     |      0 |       1 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_dispatcher                                           |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_small_boundaries                                 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_integer_dtype_raises                             |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_complex_dtype_raises                             |      0 |       1 |        1 |
| tests/test_min.py                                                      | test_min_all_inf                                                       |      0 |       1 |        1 |
| tests/test_min.py                                                      | test_min_dim                                                           |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_kernel_general_host_tma_vllm_column_major_weight_compile_error |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_large_shapes                                            |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_transposed_inputs_and_k_tails                           |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_large_shape_entrypoints                                 |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_empty                                            |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_out_resize                                       |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_capped_routes                                    |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_narrow_real_core_dim                             |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_panel_loops                                      |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_broadcast_materialize                            |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_specialized_launch_cap                           |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_out_validation                                   |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_dense_nt_out                                                   |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_nt_over_launch_cap                                      |      0 |       1 |        1 |
| tests/test_multiply.py                                                 | test_multiply_low_precision_fp8                                        |      0 |       1 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_runs_candidate_once_per_selected_case                   |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_without_override_preserves_gems_dispatch                |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_failure_cannot_be_recorded_as_passed                    |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_rejects_legacy_and_empty_case_plans                     |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_report_replaces_stale_data                              |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_unknown_or_unexecuted_case_and_all_skip_cannot_pass               |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_rejects_conflicting_cli_modes                           |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_profile_still_uses_shared_candidate_resolution                    |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_pytest_profile_plugin_dispatch                                    |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_benchmark_times_reference_and_live_override_separately            |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_profile_invokes_kernel_returns_false_for_cpu_only                 |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_profile_invokes_kernel_returns_true_for_device_event              |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_base_without_device_kernel_is_rejected                            |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_base_with_device_kernel_is_accepted                               |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_verify_base_invokes_kernel_caches_result                          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_verify_base_invokes_kernel_caches_failure                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_benchmark_cannot_claim_an_unused_override                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_case_invokes_kernel_passes                           |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_case_no_kernel_records_false                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_all_cases_run_by_default                             |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_failure_records_error                                |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_legacy_fallback_invokes_kernel                       |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_legacy_fallback_no_kernel                            |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_rejects_empty_case_plan                              |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_passes_if_all_operators_have_kernel          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_fails_if_any_operator_has_no_kernel          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_fails_if_no_kernel                           |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_fails_if_no_records                          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_does_not_downgrade_interrupt                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_rejects_conflicting_cli_modes                        |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_benchmark_runs_original_baseline_once                             |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_backward_reference_uses_original_grad_semantics                   |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_skip_native_is_not_a_pass_or_failure                              |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_reference_failure_is_not_passed                                   |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_capability_failures_are_recorded_individually_and_later_cases_run |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_failure_categories_do_not_guess_api_or_dtype_support              |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_capability_failure_does_not_continue_after_sync_failure           |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_reference_interrupt_propagates_and_leaves_unexecuted_cases        |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_capability_failure_before_invocation_keeps_zero_call_count        |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_source_skip_preserves_node_semantics_and_unexecuted_records       |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_unsupported_custom_runner_cannot_execute_candidate                |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_conflicting_modes_are_rejected                                    |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_reference_report_replaces_stale_data_and_preserves_case_skips     |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_reference_unknown_case_selection_fails                            |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness  |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_reference_mode_cannot_run_correctness_pytest                      |      1 |       0 |        1 |
| tests/core/test_reference_only.py                                      | test_reference_only_defaults_to_core_without_changing_normal_defaults  |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                                    | ModelSourceTests.test_defaults_and_once_only                           |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                                    | ModelSourceTests.test_explicit_sources_including_empty_are_preserved   |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                                    | ModelSourceTests.test_manifest_schema_and_wheel_data                   |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                                    | ModelSourceTests.test_version_preferences_preserved                    |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_contiguous                                    |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_non_contiguous                                |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_transposed_and_expanded                       |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_levels                                        |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_mutation_through_view                         |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_dispatch_stability                            |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_inference_tensor                              |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_scalar_and_empty                              |      1 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_dtype_dispatch                                |      1 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory                                                       |      1 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory_registered_on_cpu_key                                 |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_value_range                                |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_wide_values                                |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_accumulate_matches                         |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_stored_layout                              |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_hybrid_coo                                 |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_strided_storage                            |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_special_values                             |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_out                                        |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_out_stored_layout                          |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_dense_self                         |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_dense_mask                         |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_size_mismatch                      |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_sparse_dim_mismatch                |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_invalid_accumulate                 |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_rejects_dense_out                          |      1 |       0 |        1 |
| tests/test__sparse_mask_projection.py                                  | test_sparse_mask_projection_dispatch                                   |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_non_dual                                    |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_level_ignored_for_non_dual                  |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_non_contiguous                              |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_offset_and_expanded                         |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_transposed                                  |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_level0                                 |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_invalid_level_for_dual                      |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_level_is_scoped                        |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_strided                                |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_requires_grad                               |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_no_grad_mode                                |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_inference_tensor                            |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_mutation_through_view                       |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_mutation_through_tangent                    |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dispatch_stability                          |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_return_structure                            |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_vf_binding                                  |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_dual_dtype_behavior                         |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_empty_and_size_one                          |      1 |       0 |        1 |
| tests/test__unpack_dual.py                                             | test_accuracy__unpack_dual_registry_wiring                             |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_forward                              |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_forward_no_indices                   |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_int_output_size                      |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_nan                                  |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_ties                                 |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_all_negative                         |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_mixed_sign                           |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_empty_output                         |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_all_zero                             |      1 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv                                                           |      1 |       0 |        1 |
| tests/test_addcdiv.py                                                  | test_addcdiv_out                                                       |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr                                                              |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward                                                     |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward_broadcast_input                                     |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward_single_input                                        |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward_empty_dimensions                                    |      1 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr_backward_fused_kernel_count                                  |      1 |       0 |        1 |
| tests/test_allclose.py                                                 | test_allclose                                                          |      1 |       0 |        1 |
| tests/test_and_scalar.py                                               | test_and_scalar_bool                                                   |      1 |       0 |        1 |
| tests/test_and_scalar.py                                               | test_and_scalar_int                                                    |      1 |       0 |        1 |
| tests/test_and_scalar.py                                               | test_and_scalar_dtype_boundary_scalars                                 |      1 |       0 |        1 |
| tests/test_and_scalar.py                                               | test_and_scalar_uniform_input                                          |      1 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh                                                           |      1 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_special_values                                            |      1 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_out                                                       |      1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax                                                            |      1 |       0 |        1 |
| tests/test_argmax.py                                                   | test_argmax_non_inner_padding                                          |      1 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh                                                             |      1 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_various_sizes                                               |      1 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_edge_cases                                                  |      1 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_empty_tensor                                                |      1 |       0 |        1 |
| tests/test_asinh.py                                                    | test_accuracy_asinh_out                                                |      1 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_                                                            |      1 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh_                                                            |      1 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__range                                                      |      1 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__inplace_identity                                           |      1 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__special_values                                             |      1 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__noncontiguous                                              |      1 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__zero_size                                                  |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                                               | test_avg_pool1d                                                        |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                                               | test_avg_pool1d_default_stride                                         |      1 |       0 |        1 |
| tests/test_batch_norm.py                                               | test_native_batch_norm                                                 |      1 |       0 |        1 |
| tests/test_batch_norm.py                                               | test_batch_norm                                                        |      1 |       0 |        1 |
| tests/test_batch_norm.py                                               | test_batch_norm_backward                                               |      1 |       0 |        1 |
| tests/test_batch_norm.py                                               | test_native_batch_norm_no_running_stats                                |      1 |       0 |        1 |
| tests/test_batch_norm.py                                               | test_native_batch_norm_mismatched_running_stats                        |      1 |       0 |        1 |
| tests/test_batch_norm_no_update.py                                     | test_batch_norm_no_update                                              |      1 |       0 |        1 |
| tests/test_bilinear.py                                                 | test_bilinear                                                          |      1 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                                | test_bitwise_and_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                      | test_bitwise_right_shift                                               |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                      | test_bitwise_right_shift_                                              |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_bmm_backward                                                      |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_backward_real_dispatch                                            |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_backward_uses_gems_compute                                        |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_cached_numeric_backward_uses_new_gradients                        |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_matrix_backward_full_benchmark_sizes                              |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_matrix_backward_saved_tensor_hooks_restore_strides                |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_matrix_backward_single_matrix_requires_grad                       |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_numeric_backward_cached_launch_uses_forward_stream                |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_backward_matches_cpu_fp64_with_tf32                               |      1 |       0 |        1 |
| tests/test_bmm_backward.py                                             | test_zero_inner_dimension_both_overloads                               |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float                                                        |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_strided                                                |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_special_values                                         |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_integer_limits                                         |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_autograd                                               |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_complex                                                |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_negative_view                                          |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_cpu                                                    |      1 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_sparse                                                 |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices                                                      |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices_bsc                                                  |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices_batched                                              |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices_int32_buffer                                         |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices_alias_and_mutation                                   |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices_unsupported_layout_raises                            |      1 |       0 |        1 |
| tests/test_ccol_indices.py                                             | test_ccol_indices_dense_and_coo_rejected                               |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_celu_backward                                                     |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_celu_backward_saturation                                          |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_celu_backward_                                                    |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_celu_backward__leaf_error_preserves_input                         |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_celu__backward_saturation                                         |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_backward_real_dispatch                                            |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_backward_uses_gems_compute                                        |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_inplace_saved_version_is_checked                                  |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_cached_numeric_backward_uses_new_gradients                        |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_numeric_backward_cached_launch_uses_forward_stream                |      1 |       0 |        1 |
| tests/test_celu_backward.py                                            | test_celu_inplace_saved_result_layout                                  |      1 |       0 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized                                          |      1 |       0 |        1 |
| tests/test_choose_qparams_optimized.py                                 | test_choose_qparams_optimized_constant_input                           |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward                                                |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_expanded_grad                                  |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_noncontiguous_input                            |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_nan_and_boundary                               |      1 |       0 |        1 |
| tests/test_clamp_min_backward.py                                       | test_clamp_min_backward_rounded_bound                                  |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_csr                                          |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_bsr                                          |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_mutation_through_view                        |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_unsupported_layouts                          |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_dispatch_stability                           |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_dispatch_sentinel                            |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_int32_indices                                |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_batched                                      |      1 |       0 |        1 |
| tests/test_col_indices.py                                              | test_accuracy_col_indices_empty_csr                                    |      1 |       0 |        1 |
| tests/test_conj_copy.py                                                | test_conj_copy                                                         |      1 |       0 |        1 |
| tests/test_conj_copy.py                                                | test_conj_copy_out                                                     |      1 |       0 |        1 |
| tests/test_conj_copy.py                                                | test_conj_copy_with_conj_bit                                           |      1 |       0 |        1 |
| tests/test_conv3d.py                                                   | test_conv3d                                                            |      1 |       0 |        1 |
| tests/test_conv3d.py                                                   | test_conv3d_padding                                                    |      1 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d                                                  |      1 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_bias                                             |      1 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_dilation                                         |      1 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_groups                                           |      1 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_output_padding                                   |      1 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_2d                                               |      1 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_2d_dilation                                      |      1 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_1d                                               |      1 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_3d                                               |      1 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_invalid_padding                                  |      1 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_same_strided_raises                              |      1 |       0 |        1 |
| tests/test_copysign_backward.py                                        | test_copysign_backward                                                 |      1 |       0 |        1 |
| tests/test_copysign_backward.py                                        | test_copysign_backward_signed_zeros                                    |      1 |       0 |        1 |
| tests/test_copysign_backward.py                                        | test_copysign_backward_scalar                                          |      1 |       0 |        1 |
| tests/test_copysign_backward.py                                        | test_copysign_backward_expanded_grad                                   |      1 |       0 |        1 |
| tests/test_copysign_backward.py                                        | test_copysign_backward_grad_other_is_zero                              |      1 |       0 |        1 |
| tests/test_cross.py                                                    | test_cross                                                             |      1 |       0 |        1 |
| tests/test_cross.py                                                    | test_cross_default_dim                                                 |      1 |       0 |        1 |
| tests/test_cross.py                                                    | test_cross_noncontiguous_input_and_out                                 |      1 |       0 |        1 |
| tests/test_cross.py                                                    | test_cross_rejects_different_input_ranks                               |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward                              |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward_out                          |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward_extreme                      |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward_non_contiguous               |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward_out_non_contiguous           |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward_unit_dim                     |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator_backward.py                     | test_cudnn_affine_grid_generator_backward_out_dispatch                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu                                            |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_dilation                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_asymmetric                                 |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_3d                                         |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_1d                                         |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_no_bias                                    |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_bias_shapes                                |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_boundary                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_out                                        |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py                                   | test_cudnn_convolution_relu_out_no_bias                                |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim                                              |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_with_nan                                     |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_bool                                         |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim                                              |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_with_nan                                     |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_bool                                         |      1 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_dim0                                                |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad                                                           |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_                                                          |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out                                                       |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_byte                                                  |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_value_ranges                                              |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad__value_ranges                                             |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_value_ranges                                          |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_params                                                    |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_params                                                |      1 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_broadcast                                                 |      1 |       0 |        1 |
| tests/test_diag.py                                                     | test_diag                                                              |      1 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff                                                              |      1 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_3d                                                           |      1 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_prepend_append                                               |      1 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_second_order_rounding                                        |      1 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_byte                                                         |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_accuracy                                                     |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_broadcast                                                    |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p                                                   |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64                                                         |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty                                                        |      1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty_raises                                                 |      1 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout_                                                          |      1 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout__noop                                                     |      1 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu                                                               |      1 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu_                                                              |      1 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu_backward                                                      |      1 |       0 |        1 |
| tests/test_embedding_renorm_.py                                        | test_embedding_renorm_                                                 |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq                                                                |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar                                                         |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_integer_precision                                              |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_integer_precision                                       |      1 |       0 |        1 |
| tests/test_eq.py                                                       | test_eq_scalar_float_scalar                                            |      1 |       0 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2                                                      |      1 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2                                                              |      1 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2_                                                             |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py                | test_fake_quantize_learnable_per_tensor_affine                         |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py                | test_fake_quantize_learnable_per_tensor_affine_grad_factor             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                       |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor                                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar                                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_out                                                   |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_out                                                   |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_                                                      |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward_                                                    |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward                                                     |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_value_gradient_mixed_dtype                            |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_double_backward                                       |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_sliced_view                                           |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_                                                             |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_sliced_view_tensor                                           |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_strided_view                                          |      1 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_strided_view                                          |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors                                             |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_shapes                                      |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_int_bool                                    |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_zero_sized                                  |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_element_order                               |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_non_contiguous                              |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_mixed_dtype                                 |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_empty_list                                  |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_single_non_contiguous                       |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_nan_inf                                     |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_rejects_non_tensor_element                  |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax                                                              |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_with_nan                                                     |      1 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out                                                          |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ords                                        |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_list                                        |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_zero_tensor                                 |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie                                     |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie_large                               |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_nan                                         |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_non_contiguous                              |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_empty                                       |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_mixed_dtypes                                |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ord0_raises                                 |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_length_mismatch                             |      1 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_int_rejected                                |      1 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d                                             |      1 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d_backward                                    |      1 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py                  | test_functional_sym_constrain_range_for_size                           |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                          | test_accuracy_fused_moving_avg_obs_fake_quant                          |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd                                                               |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_out                                                           |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_special_values                                                |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_empty                                                         |      1 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_noncontiguous_broadcast                                       |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf                                                             |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_return_structure                                            |      1 |       0 |        1 |
| tests/test_geqrf.py                                                    | test_geqrf_zero_and_tiny_sizes                                         |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal                                                     |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar                                              |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_byte                                         |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_                                                    |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte                                               |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte_scalar                                        |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_                                             |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__byte                                        |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_range                                        |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_range                                          |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_scalar_params                                |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_params                                  |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__same_value_extremes                                |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__float_range                                 |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__int_range                                   |      1 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_float_wrap                              |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar_                                                        |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__byte                                                   |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_range                                            |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_range                                              |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_scalar_params                                    |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_scalar_params                                      |      1 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__same_value_extremes                                    |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish_                                                        |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish                                                         |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish_out                                                     |      1 |       0 |        1 |
| tests/test_hardswish.py                                                | test_hardswish_special_values                                          |      1 |       0 |        1 |
| tests/test_heaviside.py                                                | test_heaviside_tensor                                                  |      1 |       0 |        1 |
| tests/test_heaviside.py                                                | test_heaviside_out                                                     |      1 |       0 |        1 |
| tests/test_hspmm.py                                                    | test_hspmm_accuracy                                                    |      1 |       0 |        1 |
| tests/test_hspmm.py                                                    | test_hspmm_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_hspmm.py                                                    | test_hspmm_uncoalesced_input                                           |      1 |       0 |        1 |
| tests/test_iand.py                                                     | test_iand                                                              |      1 |       0 |        1 |
| tests/test_iand.py                                                     | test_iand_scalar_int                                                   |      1 |       0 |        1 |
| tests/test_iand.py                                                     | test_iand_scalar_bool                                                  |      1 |       0 |        1 |
| tests/test_im2col_backward.py                                          | test_im2col_backward                                                   |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_                                                     |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_duplicate_index_short_source                         |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_unique_index                                         |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_empty_index                                          |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce                                                      |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_noncontiguous_out_of_place                           |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_out                                                  |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_out_aliases_input                                    |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_empty_index_out_of_place                             |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_invalid_reduce                                       |      1 |       0 |        1 |
| tests/test_index_reduce.py                                             | test_index_reduce_backward                                             |      1 |       0 |        1 |
| tests/test_instance_norm.py                                            | test_instance_norm                                                     |      1 |       0 |        1 |
| tests/test_instance_norm.py                                            | test_instance_norm_running_var_recovery                                |      1 |       0 |        1 |
| tests/test_instance_norm.py                                            | test_instance_norm_running_var_non_negative                            |      1 |       0 |        1 |
| tests/test_is_any_true.py                                              | test_is_any_true                                                       |      1 |       0 |        1 |
| tests/test_is_any_true.py                                              | test_is_any_true_arbitrary_rank                                        |      1 |       0 |        1 |
| tests/test_is_any_true.py                                              | test_is_any_true_scalar_and_expand                                     |      1 |       0 |        1 |
| tests/test_is_any_true.py                                              | test_is_any_true_invalid_dtype                                         |      1 |       0 |        1 |
| tests/test_isneginf.py                                                 | test_isneginf                                                          |      1 |       0 |        1 |
| tests/test_isneginf.py                                                 | test_isneginf_out                                                      |      1 |       0 |        1 |
| tests/test_kl_div.py                                                   | test_kl_div                                                            |      1 |       0 |        1 |
| tests/test_kl_div.py                                                   | test_kl_div_zero_target                                                |      1 |       0 |        1 |
| tests/test_kl_div.py                                                   | test_kl_div_broadcast                                                  |      1 |       0 |        1 |
| tests/test_kl_div.py                                                   | test_kl_div_functional                                                 |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_                                                            |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_mixed_dtype_                                                |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_broadcast_noncontiguous_and_empty_                          |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_special_values_                                             |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_extreme_integral_exponents_                                 |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_fp64_exponent_precision_                                    |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_complex_                                                    |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_complex128_exponent_precision_                              |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_overlapping_operands_                                       |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_internally_overlapping_self_                        |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_integer_self_                                       |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_complex_to_real_                                    |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_expanding_self_                                     |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_mixed_precision_extreme_exponent_                           |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_int64_exponent_outside_int32_range_                         |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_complex_integral_extremes_                                  |      1 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_conjugated_complex_exponent_                                |      1 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_                                                       |      1 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar_                                                |      1 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal__byte                                                  |      1 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar__byte                                           |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex                                                |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_empty_batch                                    |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_empty_matrix                                   |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_triangle_is_isolated                           |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_not_positive_definite                          |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_check_errors_raises                            |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_check_errors_passes_when_definite              |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_default_arguments                              |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_binds_schema_keywords                          |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_invalid_input                                  |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_rejects_complex                                |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_beyond_max_order                               |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_max_order_supported                            |      1 |       0 |        1 |
| tests/test_linalg_cholesky_ex.py                                       | test_linalg_cholesky_ex_autograd_input_is_detached                     |      1 |       0 |        1 |
| tests/test_linalg_householder_product.py                               | test_linalg_householder_product                                        |      1 |       0 |        1 |
| tests/test_linalg_householder_product.py                               | test_linalg_householder_product_batched                                |      1 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu                                                         |      1 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu_out                                                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_random                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_random_batch                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_large_norm                                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_tiny_norm                                       |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_multitile_a6                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_nan                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_batch_consistency                               |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_diagonal                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_zero                                            |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_one_by_one                                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_empty                                           |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_errors                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_out                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_out_errors                                      |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar                                                      |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_public_api                                           |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_empty                                                |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_rank_deficient                                       |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_invalid_input                                        |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_out                                                  |      1 |       0 |        1 |
| tests/test_linalg_polar.py                                             | test_linalg_polar_out_noncontiguous_buffers                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind2                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind1                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_spd                                          |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_zero_diagonal_pivot                              |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_blocked_path                                     |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind3                                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_ind1_higher_dim                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_singular                                         |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_out                                              |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_positive_ind                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_invalid_input                                    |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_non_spd_blocked_path                             |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_blocked_path_singular                            |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_input_not_mutated                                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_out_overwrites_and_non_contiguous                |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_permutation_4x4                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                         | test_linalg_tensorinv_degenerate_leading_block                         |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10                                                             |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_                                                            |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_out                                                         |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_special_values                                              |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_empty                                                       |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_int_promotes_to_float                                       |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_backward                                                    |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_backward_expanded_grad                                      |      1 |       0 |        1 |
| tests/test_log10.py                                                    | test_log10_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                                      | test_log_sigmoid_forward                                               |      1 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                                      | test_log_sigmoid_forward_known_values                                  |      1 |       0 |        1 |
| tests/test_logical_or.py                                               | test_logical_or                                                        |      1 |       0 |        1 |
| tests/test_logical_or.py                                               | test_logical_or_                                                       |      1 |       0 |        1 |
| tests/test_lshift.py                                                   | test_lshift_tensor                                                     |      1 |       0 |        1 |
| tests/test_lshift.py                                                   | test_lshift_scalar                                                     |      1 |       0 |        1 |
| tests/test_lshift.py                                                   | test_lshift_output_overloads                                           |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH                                                                |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_non_contiguous                                                 |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_complex                                                        |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_write_through_view                                             |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_1d_raises                                                      |      1 |       0 |        1 |
| tests/test_mH.py                                                       | test_mH_0d_warns_and_conjugates                                        |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter                                           |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_                                          |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_empty                                     |      1 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_empty_                                    |      1 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd                                                         |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices                                           |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_backward                                               |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices_backward                                  |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_no_dim                                                     |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_dim                                                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_nan                                                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_no_dim_lastdim_sort                                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_no_dim_lastdim_sort_nan                                    |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_no_dim_direct_flat_nan                                     |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_tie_lower_median                                           |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_direct_duplicate_indices_select_value                      |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_reduction_boundary_dim0                                    |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_direct_public_shapes_dim0                                  |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_direct_nan_first_index_dim0                                |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_direct_non_contiguous_dim0                                 |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_direct_named_dim0_preserves_names                          |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_empty_no_dim                                               |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_extra_no_dim_dtypes                                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_bool_no_dim                                                |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_bool_no_dim_full_registration                              |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_bool_no_dim_large                                          |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_bool_no_dim_beyond_old_flat_limit                          |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_bool_dim_count_selects_first_index                         |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_full_registration_nan_semantics                            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_empty_complex_no_dim                                       |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_complex_nonempty_errors                                    |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_empty_reduced_dim_raises                                   |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_empty_output_unsupported_dtype                             |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_scalar_dim                                                 |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_high_dim_semantics                                         |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_large_width                                                |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_float64_key_select                                         |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_float64_key_select_nan_first_index                         |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_extended_lastdim_width                                     |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_lastdim_sort_unique_exact_index                            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_lastdim_sort_1536_unique_exact_index                       |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_fp32_key_select_boundaries                                 |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_fp32_key_select_unique_exact_index                         |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_fp32_key_select_nan_first_index                            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_fp32_key_select_duplicates_infinities_and_zeros            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_fp32_key_select_signed_zero_bits                           |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_f16_key_select_boundaries                                  |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_fp16_key_select_unique_exact_index                         |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_f16_key_select_nan_first_index                             |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_f16_key_select_width640_keepdim                            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_f16_key_select_duplicates_infinities_and_zeros             |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_f16_key_select_signed_zero_index_bits                      |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_f16_key_select_width640_nonlast_and_no_dim                 |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_large_width_nan_first_index                                |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_no_dim_fallback_nan                                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_non_lastdim_fallback_nan_first_index                       |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_strided_nonlast_large_reduction_semantics                  |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_strided_nonlast_large_reduction_out                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_strided_nonlast_named_dim_preserves_names                  |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_large_width_duplicate_indices_select_value                 |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_int_lastdim_select_boundaries                              |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_int_lastdim_select_unique_exact_index                      |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_int_lastdim_select_all_equal                               |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_out                                                        |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_out_error_paths                                            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_dim_values_out                                             |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_dim_values_out_python_api                                  |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_dim_values_out_wrong_device                                |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_error_paths                                                |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_no_dim                                            |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_ties_and_special_values                           |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_nan                                               |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_no_dim_non_contiguous                             |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_is_a_graph_node                                   |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_dim                                               |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_dim_ties_follow_saved_index                       |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_dim_nan_follows_saved_index                       |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_requires_grad_inputs                              |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_no_dim_large                                      |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_no_dim_large_duplicate_median                     |      1 |       0 |        1 |
| tests/test_median.py                                                   | test_median_backward_dim_non_contiguous                                |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min                                                               |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward                                                      |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward_ties                                                 |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward_nan_forward_gap                                      |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward_dim                                                  |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward_dim_ties                                             |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward_dim_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_min.py                                                      | test_min_backward_grid_stride_and_large_grid_limit                     |      1 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm                                                                |      1 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_broadcast_stride_zero                                          |      1 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_out_vllm_tma_column_major_weight                               |      1 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_self_transpose                                                 |      1 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_out_self_transpose                                             |      1 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward                                                 |      1 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward_scalar_grad                                     |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply                                                          |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply_scalar                                                   |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply_low_precision                                            |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply_scalar_low_precision                                     |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian                                                         |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_large_flat                                              |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_hygon_flat_above_block_limit                            |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim                                                     |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_large_radix_path                                        |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_all_nan_rows                                            |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out                                                     |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values                                              |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_large_int                                    |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_non_contiguous_out                           |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_empty                                                   |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out_empty                                               |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_empty                                               |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_bool_unsupported                                        |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_byte_boundaries                                         |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out_byte_boundaries                                     |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_byte_boundaries                                     |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_byte_boundaries                              |      1 |       0 |        1 |
| tests/test_native_batch_norm_legit.py                                  | test_native_batch_norm_legit                                           |      1 |       0 |        1 |
| tests/test_native_batch_norm_legit.py                                  | test_native_batch_norm_legit_no_stats                                  |      1 |       0 |        1 |
| tests/test_native_batch_norm_legit.py                                  | test_native_batch_norm_legit_out                                       |      1 |       0 |        1 |
| tests/test_ne_.py                                                      | test_ne_                                                               |      1 |       0 |        1 |
| tests/test_ne_.py                                                      | test_ne_scalar_                                                        |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_3d                          |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_2d                          |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_ragged_idx                  |      1 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_zero_length                 |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_accuracy_nested_tensor_storage_offsets                            |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_from_shared_buffer_views            |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_stored_offsets_with_gap             |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_empty_nested                        |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_scalar_nesting                      |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_cpu_nested                          |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_aliases_native_metadata             |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_non_nested_error                    |      1 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py                            | test_nested_tensor_storage_offsets_dispatch_stability                  |      1 |       0 |        1 |
| tests/test_new_full.py                                                 | test_new_full                                                          |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                        |    653 |      52 |      705 |
|                        filepath                         |                              function                               | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_nll_loss2d_forward.py                        | test_nll_loss2d_forward                                             |      1 |      0 |       0 |        1 |
| tests/test_nonzero_numpy.py                             | test_nonzero_numpy                                                  |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_accuracy_not_equal                                             |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                 | test_accuracy_not_equal_scalar                                      |      1 |      0 |       0 |        1 |
| tests/test_or_scalar.py                                 | test_or_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_pad_circular.py                              | test_pad_circular                                                   |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                     | test_pdist                                                          |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                     | test_pdist_p1                                                       |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                     | test_pdist_pinf                                                     |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                     | test_pdist_p_general                                                |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                     | test_pdist_p0                                                       |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                     | test_pdist_p_large                                                  |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle                                                |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle_out                                            |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_dispatch_and_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_saved_hooks_and_fresh_data                                     |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_nondefault_stream                                              |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_polygamma_derivative_wide_positive_domain                      |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_negative_order_autograd_error_and_no_mutation                  |      1 |      0 |       0 |        1 |
| tests/test_polygamma_backward.py                        | test_higher_order_index_uses_compact_derivative_loop                |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put                                                            |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_dtypes                                                     |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_accumulate_duplicates                                      |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_negative_index                                             |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_index_bounds                                               |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_index_out_of_range                                         |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_non_contiguous_high_rank                                   |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_storage_offset                                             |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_non_contiguous_index_and_source                            |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_empty_index                                                |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_zero_sized_self                                            |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_does_not_mutate_self                                       |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_device_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_invalid_dtypes                                             |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_index_source_diff_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_out_non_contiguous_out                                     |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_out_invalid                                                |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_out_error_leaves_out_untouched                             |      1 |      0 |       0 |        1 |
| tests/test_put.py                                       | test_put_complex32_rejected                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_gru.py                             | test_quantized_gru                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_gru.py                             | test_quantized_gru_packed_data                                      |      1 |      0 |       0 |        1 |
| tests/test_randint.py                                   | test_randint                                                        |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_uses_flag_gems_view_path                                  |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_complex_view_semantics                                    |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_noncontiguous_complex_view                                |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_non_complex_returns_input                                 |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_float8_returns_input                                      |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_autograd_view_relation                                    |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_view_version_tracking                           |      1 |      0 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_nonleaf_inplace_view_replay                     |      1 |      0 |       0 |        1 |
| tests/test_reglu.py                                     | test_reglu                                                          |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat                                                         |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_zero_repeat                                    |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_registered_dispatch                            |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_single_kernel                                  |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_noncontiguous_input                |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_storage_offset                     |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_independent_storage                |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_zero_dim                           |      1 |      0 |       0 |        1 |
| tests/test_resolve_conj.py                              | test_resolve_conj                                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell                                         |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_zero_sized                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_invalid_input                           |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_complex_rejected                        |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_autograd_graph                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_keyword_arguments                       |      1 |      0 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu                                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu_                                                         |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_runtime_tuple_keys_preserve_nested_abi_without_values          |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive             |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_include_dtype_and_alignment                  |      1 |      0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_pointwise_schema_preserves_explicit_constexpr_arguments        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_all_negative_logits  |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_weights_match_output |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_forward                                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                            | test_select_scatter                                                 |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                            | test_select_scatter_with_self_overlapping_input                     |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_vjp                                                            |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_always_zero                                               |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_registered_forward_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_pointwise_autograd                                             |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_fresh_gradients                                       |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_current_stream_and_hooks                              |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_saved_tensor_hook_layout                              |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_gradient_is_independent_and_writable                      |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_backward_does_not_retain_input_values                     |      1 |      0 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward_oob_end                                         |      1 |      0 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward_oob_start                                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d                                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_geometry                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_int_vs_triple_args                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_unbatched_input                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_out                                        |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_out_unbatched                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_empty_output                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_empty_batch                                |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_zero_in_channels                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_invalid_arguments                          |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py                 | test_soft_margin_loss_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm                                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_rejects_shape_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_dense_mat1_fallback                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_dense_mat1_uses_gems_addmm                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out_resize                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_dispatch_reaches_gems_impl                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out_dense_mat1                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_out_overload_dispatch_reaches_gems_impl                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_explicit_size                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_infer_size                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_rejects_bad_layout                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap    |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum                                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_keeps_layout_not_values                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_explicit_zeros                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_empty_input                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_unsorted_columns                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_out                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_rejects_bad_request                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__identity                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__sparse_dims_grow                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__hybrid_sparse_dims_grow                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow_complex                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__empty_reinterpret                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__non_empty_rejects                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__rejects_non_coo                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_uncoalesced                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_all                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_negative                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_keeps_structural_zeros                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_hybrid_dense_dims                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_input                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_zero_size_dims                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_integer_promotion                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_duplicate_dim_raises                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_out_of_range_dim_raises                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dense_input_raises                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_csr_input_raises                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out_dtype_mismatch_raises                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype_accumulator_precision                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_complex                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_reaches_gems_impl                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_covers_every_overload                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_matches_aten                            |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py            | test_special_chebyshev_polynomial_t                                 |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py            | test_special_chebyshev_polynomial_t_out_of_domain                   |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py            | test_special_chebyshev_polynomial_t_degrees                         |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py            | test_special_chebyshev_polynomial_t_tensor_degree                   |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py            | test_special_chebyshev_polynomial_t_out                             |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_t.py            | test_special_chebyshev_polynomial_t_rejects_unsupported_dtype       |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_out                                             |      1 |      0 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_                                                |      1 |      0 |       0 |        1 |
| tests/test_special_i0e.py                               | test_special_i0e                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_i0e.py                               | test_special_i0e_out                                                |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out                                              |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_eps_none                                         |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_extreme_values                                   |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_nan_input                                        |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_inf_input                                        |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out_of_range                                     |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out_eps_none                                     |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out_out_of_range                                 |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out_extreme_values                               |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out_nan_input                                    |      1 |      0 |       0 |        1 |
| tests/test_special_logit.py                             | test_special_logit_out_inf_input                                    |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_layout                                             |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_boundary_values                                    |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_out                                                |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_out_promoted                                       |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_rejects_unsupported_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_rejects_non_tensor_input                           |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                               | test_special_psi_out_rejects_incompatible_dtype                     |      1 |      0 |       0 |        1 |
| tests/test_special_sinc.py                              | test_special_sinc                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_sinc.py                              | test_special_sinc_small_int                                         |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_vector_rhs                                             |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_identity                                               |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_rejects_matrix_rhs                                     |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_rejects_left_false                                     |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_rejects_device_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_requires_csr                                           |      1 |      0 |       0 |        1 |
| tests/test_spsolve.py                                   | test_spsolve_requires_square                                        |      1 |      0 |       0 |        1 |
| tests/test_stack.py                                     | test_stack                                                          |      1 |      0 |       0 |        1 |
| tests/test_stack.py                                     | test__stack                                                         |      1 |      0 |       0 |        1 |
| tests/test_stack.py                                     | test__stack_dim_out_of_range                                        |      1 |      0 |       0 |        1 |
| tests/test_stack.py                                     | test__stack_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_stack.py                                     | test__stack_dim_out_of_range_single_input                           |      1 |      0 |       0 |        1 |
| tests/test_stack.py                                     | test__stack_zero_sized                                              |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                                 | test_subtract                                                       |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                                 | test_subtract_                                                      |      1 |      0 |       0 |        1 |
| tests/test_swiglu.py                                    | test_swiglu                                                         |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                            | test_typed_pointer                                                  |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                            | test_typed_pointer_reinterpret_with_offset                          |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                            | test_typed_pointer_as_is                                            |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                            | test_strided_buffer_slice                                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype        |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_optional_grads                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_noncontiguous                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_end_to_end                       |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_reshaped_workspace               |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_empty                            |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_special_values                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_requires_no_grad                 |      1 |      0 |       0 |        1 |
| tests/test_topk.py                                      | test_topk                                                           |      1 |      0 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_3d_lastdim                                                |      1 |      0 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_non_contiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic          |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz                                                          |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_edge_cases                                               |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_large_reduction                                          |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_empty_input                                              |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_single_length_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_invalid_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_int_promotion                                            |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_fp64                                                     |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_complex                                                  |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_bool                                                     |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_invalid_dx                                               |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_empty_dim_ordering                                       |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_single_length_dim_ordering                               |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_bool_complex_ordering                                    |      1 |      0 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide                                                    |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_                                                   |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_out                                                |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_scalar                                      |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_scalar_                                     |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_scalar_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_inplace_dispatch                            |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform_                                                       |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform                                                        |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform_rejects_inverted_interval                              |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform_upper_bound_zero                                       |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_acc_false                                     |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_acc_true                                      |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_index_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_error_all_none                                |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_error_too_many_indices                        |      1 |      0 |       0 |        1 |
| tests/test_unsafe_index_put.py                          | test_unsafe_index_put_mixed_none_and_tensor                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                    | test_upsample_bilinear2d_aa                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                    | test_upsample_bilinear2d_aa_downsampling                            |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                    | test_upsample_bilinear2d_aa_non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                    | test_upsample_bilinear2d_aa_empty_and_singleton                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d.py                        | test_upsample_nearest2d                                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact3d.py                  | test_upsample_nearest_exact3d                                       |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args                                |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_invalid                        |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_dense_and_scalar               |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_invalid_high_rank              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_values_nnz                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_singleton_uncoalesced_values   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_strided_offset                 |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_error_across_tiles             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_index_dtype_message            |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py           | test_validate_sparse_coo_tensor_args_dispatch                       |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                  | test_var_mean                                                       |      1 |      0 |       0 |        1 |
| tests/test_weight_int4pack_mm.py                        | test_weight_int4pack_mm                                             |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked                             |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked_empty_batch                 |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked_empty_weight_dimension      |      1 |      0 |       0 |        1 |
| tests/test_wrapped_quantized_linear_prepacked.py        | test_wrapped_quantized_linear_prepacked_rejects_vector_input        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare   |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_kunlunxin_flash_negative_tail                                  |      0 |      0 |       1 |        1 |
| tests/test_sign_backward.py                             | test_backward_input_device_guard                                    |      0 |      0 |       1 |        1 |
| tests/test_special_sinc.py                              | test_special_sinc_float8                                            |      0 |      0 |       1 |        1 |
| tests/test_topk.py                                      | test_topk_radix_tle_large_fp32_k256_correctness                     |      0 |      0 |       1 |        1 |
| tests/test_topk.py                                      | test_topk_ascend_dsa                                                |      0 |      0 |       1 |        1 |
| tests/test_subtract_.py                                 | test_subtract_float_alpha_rejected                                  |      0 |      1 |       0 |        1 |
| tests/test_subtract_.py                                 | test_subtract__float_alpha_rejected                                 |      0 |      1 |       0 |        1 |
| TOTAL                                                   |                                                                     |    289 |      2 |       6 |      297 |
