|                             filepath                             |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                                   | tests/ppu/test_gemm_runtime.py                                           |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_linalg_eigvalsh_kunlunxin.py                | test_klx_eigvalsh_rotation_scale                                         |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_strided_nan                                          |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_empty_axis                                           |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_wide_dtype                                           |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_strided_out                                          |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_sampled_rows                                         |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_out_alias                                            |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_out_contract                                         |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_negative_output                                      |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_validate_both_outputs_before_write                   |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_inference_output_guard                               |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_shared_output_version                                |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_private_output_version                               |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_grid_stride                                          |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_column_tail                                          |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_overlapping_tail                                     |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_odd_row_pairs                                        |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_same_out                                             |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_ascend_legacy_double_nan                                    |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_negative_views                                     |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_rounded_ties                                       |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                      | test_w4a8_g128_matches_reference                                         |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                      | test_w4a8_g128_decode_is_repeatable                                      |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_poles_and_signed_zero                                 |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_dynamic_view                                          |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_grid_stride                                           |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_reject_overlapping_writes                             |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_strided_launch_reuse                                  |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_crossover                                             |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_strided_guards                                        |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_wave_boundary                                         |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__reject_before_mutation                                       |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__reject_integer                                               |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__saved_values_and_negative_gradient                           |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__saved_output_version                                         |      0 |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_ascend_strided_grad                             |      0 |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_default_stride                                  |      0 |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_aliased_operands                                |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats_empty                                              |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                   | test_bf16_stable_rows                                                    |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                   | test_torch_sort_stable_dispatches_bf16_rows                              |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_scalar_clamp_and_grad                                   |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_scalar_clamp_inplace_alias                              |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_clamp_lone_nan_bound                                    |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_tensor_clamp                                            |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_clamp_max_inplace_checks_finite_overflow                     |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_fp8                                                   |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip__fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward.py                        | test_convolution_double_backward                                         |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                     | test_accuracy_cslt_sparse_mm                                             |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                     | test_accuracy_cslt_sparse_mm_with_alpha                                  |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                     | test_accuracy_cslt_sparse_mm_transpose                                   |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_ascend_cumsum_widened_block_carry                                   |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_ascend_cumsum_reuses_programs                                       |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_mthreads_cumsum_dense_transpose_output_layout                       |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_mthreads_cumsum_widened_loads                                       |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_mthreads_functional_row_scan_dtype_and_strided_view                 |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_ascend_explicit_dtype                                        |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_ascend_scalar                                                |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_ascend_scalar_invalid_dim                                    |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_kunlunxin_cumsum_dtype_layout_contract                              |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_hygon_alignment                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_ascend_short_bags                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mthreads_launch                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_max                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_masked_indices                               |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                               | test_special_exp2_large_fp32                                             |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                               | test_special_exp2_float8                                                 |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                               | test_special_exp2_sdnn_boundary                                          |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_saved_state_arithmetic_range               |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_dynamic_broadcast_tail                                              |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_dynamic_mixed_stride                                                |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_special_values_and_wide_exponents                                   |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_bounded_exponent_guard                                              |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_small_bounded_tiles                                     |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_normal_and_exceptional_tiles                            |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_complex_broadcast                                                   |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_broadcast_grad                                          |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_negative_view_grad                                      |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_gradient_across_double_overflow                         |      0 |      0 |       1 |        1 |
| tests/test_foreach_reduction_large.py                            | test_klx_foreach_norm_final_tile_limit                                   |      0 |      0 |       1 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_native_ref                  |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_2048x2048_extreme_large_size             |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_4096x4096_extreme_large_size             |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_5d_64x64x64_large_size                   |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_5d_128x128x128_very_large_size           |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_accuracy                                             |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_large_weight_offset                                  |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_core_api                                             |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_invalid_core_limit                                   |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_core_api_unavailable                                 |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_group_boundaries                                     |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_rejects_invalid_group_list_type                      |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_rejects_invalid_metadata                             |      0 |      0 |       1 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__ascend_large_grid                                        |      0 |      0 |       1 |        1 |
| tests/test_heaviside_.py                                         | test_heaviside__unsupported_dtype                                        |      0 |      0 |       1 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy_noncontiguous_indices                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_fp64_rejected                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum              |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large    |      0 |      0 |       1 |        1 |
| tests/test_log_normal_.py                                        | test_log_normal__empty                                                   |      0 |      0 |       1 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_device_guard                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                            | test_mm_w8a8_mthreads_long_k_tail                                        |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                            | test_mm_w8a8_mthreads_long_k_fp32                                        |      0 |      0 |       1 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_preflight_runs_candidate_once_per_selected_case                     |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_preflight_without_override_preserves_gems_dispatch                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_preflight_failure_cannot_be_recorded_as_passed                      |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_preflight_rejects_legacy_and_empty_case_plans                       |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_preflight_report_replaces_stale_data                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_unknown_or_unexecuted_case_and_all_skip_cannot_pass                 |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_preflight_rejects_conflicting_cli_modes                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_profile_still_uses_shared_candidate_resolution                      |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_pytest_profile_plugin_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_benchmark_times_reference_and_live_override_separately              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_profile_invokes_kernel_returns_false_for_cpu_only                   |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_profile_invokes_kernel_returns_true_for_device_event                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_base_without_device_kernel_is_rejected                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_base_with_device_kernel_is_accepted                                 |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_verify_base_invokes_kernel_caches_result                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_verify_base_invokes_kernel_caches_failure                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_benchmark_cannot_claim_an_unused_override                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_case_invokes_kernel_passes                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_case_no_kernel_records_false                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_all_cases_run_by_default                               |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_failure_records_error                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_legacy_fallback_invokes_kernel                         |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_legacy_fallback_no_kernel                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_rejects_empty_case_plan                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_session_passes_if_all_operators_have_kernel            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_session_fails_if_any_operator_has_no_kernel            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_session_fails_if_no_kernel                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_session_fails_if_no_records                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_does_not_downgrade_interrupt                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                           | test_kernel_check_rejects_conflicting_cli_modes                          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_benchmark_runs_original_baseline_once                               |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_backward_reference_uses_original_grad_semantics                     |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_skip_native_is_not_a_pass_or_failure                                |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_reference_failure_is_not_passed                                     |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_capability_failures_are_recorded_individually_and_later_cases_run   |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_failure_categories_do_not_guess_api_or_dtype_support                |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_capability_failure_does_not_continue_after_sync_failure             |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_reference_interrupt_propagates_and_leaves_unexecuted_cases          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_capability_failure_before_invocation_keeps_zero_call_count          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_source_skip_preserves_node_semantics_and_unexecuted_records         |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_unsupported_custom_runner_cannot_execute_candidate                  |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_conflicting_modes_are_rejected                                      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_reference_report_replaces_stale_data_and_preserves_case_skips       |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_reference_unknown_case_selection_fails                              |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness    |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_reference_mode_cannot_run_correctness_pytest                        |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                                | test_reference_only_defaults_to_core_without_changing_normal_defaults    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                              | ModelSourceTests.test_defaults_and_once_only                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                              | ModelSourceTests.test_explicit_sources_including_empty_are_preserved     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                              | ModelSourceTests.test_manifest_schema_and_wheel_data                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                              | ModelSourceTests.test_version_preferences_preserved                      |      1 |      0 |       0 |        1 |
| tests/test__fft_c2r.py                                           | test__fft_c2r_1d                                                         |      1 |      0 |       0 |        1 |
| tests/test__fft_c2r.py                                           | test__fft_c2r_2d                                                         |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual                                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_alias                                           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_level                                           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_non_float_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_no_active_level                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_shape_mismatch                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_double_dual_rejected                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_requires_grad_primal                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_reentry_guard_requires_inference_mode           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_inference_mode                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                         | test_accuracy__make_dual_registration_wiring                             |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                            | test_sobol_engine_scramble_                                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_dim_forms                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_dim_forms_large                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_zero_nnz_and_zero_axis                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_stored_offsets                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_out                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_uncoalesced_self                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_duplicate_coordinates                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_special_values                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_copy_special_values                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_regather_rejects_non_float_dtypes              |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_negative_dense_self                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_negative_out_of_range_dim                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_negative_aliased_dim                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                               | test_sparse_sum_backward_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos                                                                |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                               | test_acos_backward_fused_kernel_count                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                | test_adaptive_max_pool1d_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                | test_adaptive_max_pool1d_list_output_size                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                | test_adaptive_max_pool1d_edge_cases                                      |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                       | test_add_rms_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                             | test_addmm_                                                              |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_backward_preserves_forward_view_semantics                     |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_backward_single_kernel                                        |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_metadata                                                 |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_mutation_propagates                                      |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_metadata_layouts                                         |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_expanded_input                                           |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_zero_numel                                               |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_zero_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_storage_offset                                           |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_mutation_propagates_layouts                              |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                              | test_alias_view_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_accuracy_aminmax_no_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax                                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_zero                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_inf                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_int                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_nan                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_out_resizes_and_aliases                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_out_rejects_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_empty_matches_aten                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_coordinate_view                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_no_dim_strided                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_ties                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_zero_ties_in_tail                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_selective_gradient                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_noncontiguous_and_nan                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_single_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_apply_rotary_pos_emb.py                               | test_apply_rotary_pos_emb                                                |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                            | test_arcsinh                                                             |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                            | test_arcsinh_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                                      | test_w4a8_g128_packer_rejects_invalid_contracts                          |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_shapes                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_layouts                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_retain_and_accumulate                                |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_saved_input_version                                  |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_no_grad                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_half_rounding_boundary                               |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_float64                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_double_backward_matches_native                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_no_torch_compute                                     |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_                                                     |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward__leaf_error_preserves_input                          |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_inplace_saved_version_is_checked                                    |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_unary_plan_consumes_fresh_gradients_and_saved_hook_layout           |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_unary_plan_uses_current_stream_after_warmup                         |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_native_cuda_low_precision_rounding_regression                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_recursive_higher_derivatives_match_native                           |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_conjugate_imaginary_loss                                            |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh_                                                              |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__range                                                        |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__inplace_identity                                             |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__zero_size                                                    |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d                                                          |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_unbatched                                                |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_unbatched                                       |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_rejects_batched_grad_for_unbatched_input        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_reduce.py                         | test_accuracy_batch_norm_backward_reduce                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats                                                    |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                 | test_bitwise_and_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                 | test_bitwise_and_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                                  | test_bitwise_or_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                                  | test_bitwise_or_tensor_                                                  |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward_views_higher_order                              |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward_views_one_input                                 |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_general_backward_first_order_only_contract                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_strided                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_fractional                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_requires_grad                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_integer_limits                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_negative_view                                             |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_graph_backward_matches_dispatched_input_arity                   |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_backward_views_higher_order                                     |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_backward_views_one_input                                        |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil                                                                |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_                                                               |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_abstract_never_launches                                        |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_fake_backward_never_launches                                   |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_real_tensors_keep_triton                                       |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_registered_compile                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                                   | test_cholesky_inverse                                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                                   | test_cholesky_inverse_upper                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                                   | test_cholesky_inverse_batch                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp                                                               |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp_preserves_wide_values                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp_scalar_checks_finite_overflow                                 |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip                                                       |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_                                                      |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_low_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip__low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip__value_ranges                                         |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_value_ranges_byte                                     |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_scalar_conversion                                     |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_dtype_extremes                                        |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_nan_propagation                                       |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack                                                        |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_exception_column_stack                                              |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack_rejects_mismatched_rank                                |      1 |      0 |       0 |        1 |
| tests/test_conj_copy.py                                          | test_conj_copy                                                           |      1 |      0 |       0 |        1 |
| tests/test_conj_copy.py                                          | test_conj_copy_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_conj_copy.py                                          | test_conj_copy_with_conj_bit                                             |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                             | test_conv3d                                                              |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                             | test_conv3d_padding                                                      |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_supported                                 |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_extended_parameters                       |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_groups_raise                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_arguments_raise                            |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_rejects_triplet_hyperparameters                    |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unsupported_dtype_raise                            |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unbatched_3d_matches_pytorch                       |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_self_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_dtype_conversion                              |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_nonempty_shrink_raises                        |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_nonempty_grow                                 |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                              | test_cosine_embedding_loss                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_1d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_1d_dilation                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_2d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_large_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_2d_dilation                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_2d_asymmetric                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_3d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_3d_dilation                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_1d_asymmetric                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_3d_asymmetric                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_channel_counts_2d                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_channel_counts_1d_3d                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_pointwise_escape                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_scalar_params                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_output_shape                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_output_shape_grid                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_non_contiguous_input                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_non_contiguous_weight                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_interface                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_edge_cases                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_invalid_ndim                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_of_bound                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_edge_coordinates                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_all_out_of_bound                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_accumulation                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_non_finite_grid                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_non_finite_grad_output                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_float64                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_invalid_inputs                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_resize                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_resize_warns                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_strided                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_dtype_mismatch                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum                                                              |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_operator_contract_cumsum_column_grid                                |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_operator_contract_cumsum_out                                        |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_operator_contract_cumsum_empty_scalar_and_chunks                    |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_view_rounding                                                |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_scalar_invalid_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_out_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_random                                                          |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_random_batch                                                    |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_positive_definite                                               |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_negative_determinant                                            |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_diagonal                                                        |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_singular                                                        |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_errors                                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_backward.py                                  | test_diagonal_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_strided                                                         |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_strided_views                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_sparse_coo                                                      |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_sparse_compressed                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_nested                                                          |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_matches_reference_table                                         |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_aliases_agree                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_is_dispatch_free                                                |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_dtype_and_device_independence                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_requires_grad_and_meta                                          |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_arg_validation                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_with_registration_active                                        |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide                                                              |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_low_precision                                                |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_low_precision_value_ranges                                   |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_sentinel_divisors                                            |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_scalar_params                                                |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_scalar_params_low_precision                                  |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                          | test_dunder_or                                                           |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                          | test_dunder_or_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag                                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_forward_only                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_bag                                            |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_index                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_strided_weighted                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mixed_indices_negative_padding                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_native_abi                                            |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_large_float64                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_nonfinite_and_ties                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_empty_table                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_values                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_after_warmup                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_metadata                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_matches_embedding_bag                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_index_dtypes                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_noncontiguous_inputs                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_validation                                          |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                              | test_equal                                                               |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                              | test_equal_integer_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_special_exp2                                                        |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_special_exp2_small_int                                              |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2                                                                |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2_                                                               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py          | test_fake_quantize_learnable_per_tensor_affine                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py          | test_fake_quantize_learnable_per_tensor_affine_grad_factor               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_empty            |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn                                                          |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn_complex32                                                |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn_complex128                                               |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn_default_s                                                |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_dim_sweep                                  |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_cpu_oracle                                 |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_native_dropout                             |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_empty_gems_cpu_oracle                      |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq      |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_efficient_attention_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_efficient_attention_backward                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_flash_attention_backward                         |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_tensor_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_single_input_gradient                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_backward_grad_fn                                               |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_scalar_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py                            | test_large_foreach_reduction_on_device                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py                            | test_large_foreach_norm_multichunk_on_device                             |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py                     | test_accuracy_fractional_max_pool3d_backward                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam                                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_amsgrad_history                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_grad_scale                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_preserves_inputs_with_grad_scale                         |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward                             |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_per_channel                 |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_fq_switch                   |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_mask_parts                  |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_mask_extremes               |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_symmetric                   |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_non_contiguous              |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_empty                       |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_0d                          |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_boundary                    |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_mismatched_qparams_rejected |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_int_rejected                |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_updated_qparams             |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_fp64_full_precision         |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py            | test_fused_moving_avg_obs_fq_helper_backward_reciprocal_mul_regression   |      1 |      0 |       0 |        1 |
| tests/test_gcd_.py                                               | test_gcd_                                                                |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_values                                                          |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_tile_config                                                     |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_element_order                                                   |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_strided_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_mixed_dtype                                                     |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_invalid_rank                                                    |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_unsupported_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_invalid_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_non_tensor_operand                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_zeros_4d_small                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_zeros_4d_medium                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_all_padding_modes                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_upsample                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_downsample                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_grid_out_of_bounds_zeros                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_grid_out_of_bounds_border                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_nan_in_grid                                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_align_corners_difference                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_identity_grid                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_invalid_input_dimensions                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_invalid_mode                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_invalid_padding_mode                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_bicubic_5d_not_supported                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small_align_corners      |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_all_padding_modes                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_upsample                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_downsample                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBicubic4D.test_bicubic_zeros_4d_small                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBicubic4D.test_bicubic_all_padding_modes                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSample5D.test_5d_nearest_zeros_small                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSample5D.test_5d_all_modes_padding                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSample5D.test_5d_bicubic_not_supported                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_1x1_minimum_size                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_2x2_small_size                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_4x4_small_size                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_256x256_large_size                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_512x512_very_large_size                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_1024x1024_very_large_size                |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor_                                                          |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__float_range                                              |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__int_range                                                |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__small_shapes_float                                       |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__same_value_extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_hardswish_backward.py                                 | test_hardswish_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_heaviside_.py                                         | test_heaviside_                                                          |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                              | test_hspmm_accuracy                                                      |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                              | test_hspmm_non_contiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_hspmm.py                                              | test_hspmm_uncoalesced_input                                             |      1 |      0 |       0 |        1 |
| tests/test_hypot_backward.py                                     | test_hypot_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_hypot_backward.py                                     | test_hypot_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_hypot_backward.py                                     | test_hypot_backward_mixed_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_hypot_backward.py                                     | test_hypot_backward_grad_fn                                              |      1 |      0 |       0 |        1 |
| tests/test_hypot_backward.py                                     | test_hypot_backward_bfloat16_scalar_reduction                            |      1 |      0 |       0 |        1 |
| tests/test_hypot_backward.py                                     | test_hypot_backward_single_input_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                                   | test_igammac_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_tensor_value                                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_duplicate_index                                          |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_large_row_fill                                           |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_grid_stride                                              |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_noncontiguous_int32_inplace                              |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_int64_tail_inplace                                       |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_int64_tail_out_of_place                                  |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_int64_tail_strided                                       |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_int64_tail_launch_partition                              |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_int64_copy_tail_launch_partition                         |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                         | test_index_fill_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test_indices_copy_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_out_noncontiguous_out                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                       | test__indices_copy_noncoo_layout_raises_not_implemented                  |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse                                                             |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse_batch                                                       |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse_requires_pivoting                                           |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse_identity_product                                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                            | test_inverse_unsupported_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                            | test_isclose                                                             |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                              | test_istft_roundtrip                                                     |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                              | test_istft_1d_signal                                                     |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                              | test_istft_variants                                                      |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                              | test_istft_center_false                                                  |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                              | test_istft_errors                                                        |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                            | test_l1_loss                                                             |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                            | test_l1_loss_int_reduction                                               |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                            | test_l1_loss_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                            | test_l1_loss_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                            | test_l1_loss_functional                                                  |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                            | test_l1_loss_invalid_reduction                                           |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                                | test_le_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                                | test_le_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_lgamma.py                                             | test_lgamma                                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma.py                                             | test_lgamma_                                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma.py                                             | test_lgamma_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_single_element                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_uses_autograd_function                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_requires_grad_mode                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test__linalg_eigvals                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test__linalg_eigvals_complex                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test__linalg_eigvals_batched                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test_linalg_eigvals                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test_linalg_eigvals_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test_linalg_eigvals_out_resize                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test_linalg_eigvals_out_dtype_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test_linalg_eigvals_out_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvals.py                                     | test_linalg_eigvals_out_float64                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                               | test_linalg_ldl_factor_ex                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_random_input                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_rectangular_batched                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_pivot_modes                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_matches_rule                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_forward_unchanged                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py                       | test_linalg_lu_factor_ex_backward_check_errors                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_default_identity                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_float64_tolerance_precision             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_well_separated_spectrum                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_rank_deficient                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_matches_adjoint                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tolerance_combinations                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_per_batch_tolerance                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_broadcast_tolerance                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_false                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_true                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_order_33                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_shapes                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_general_large_shapes                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_general_dense_low_rank                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_device                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_official_dtype_contract                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_negative_tolerances                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_extreme_scales                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tolerance_precision                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_deflated                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_batched                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_empty_validates_tolerances              |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar_backward.py                              | test_linalg_polar_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar_backward.py                              | test_linalg_polar_backward_partial_outputs                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar_backward.py                              | test_linalg_polar_backward_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar_backward.py                              | test_linalg_polar_backward_loss                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                     | test_linalg_svdvals                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                     | test_linalg_svdvals_batch                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                     | test_linalg_svdvals_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | test_linspace                                                            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_dtype_and_endpoints                        |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_cpu_allocation_options                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_default_and_meta_device                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_existing_step_rejection                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_endpoints                             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation              |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_allocation_options                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                        | test_log_normal_                                                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2                                                          |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_non_finite                                               |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_single_sided                                    |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_equals_and_steps                                |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_non_finite                                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_registered_autograd_key                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_functional                                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_empty_and_scalar                                |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_accuracy_matches_native                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                         | test_logaddexp2_backward_rejects_complex                                 |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit                                                               |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_                                                              |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                              | test_logit_out_non_contiguous_out                                        |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                                 | test_lt                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                                 | test_lt_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py                  | test_make_per_channel_quantized_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py                  | test_make_per_channel_quantized_tensor_float_zero_points                 |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py                  | test_make_per_channel_quantized_tensor_noncontiguous                     |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py                  | test_make_per_channel_quantized_tensor_empty                             |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py                  | test_make_per_channel_quantized_tensor_float_input                       |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py                  | test_make_per_channel_quantized_tensor_unsupported_dtype                 |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward_kernel_boundaries                   |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward_mask_extremes                       |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward_extended_dtypes                     |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward_broadcast                           |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward_preserves_layout                    |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_masked_select_backward_broadcast_metadata                           |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_masked_select_backward_broadcast_nonzero_storage_offset             |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_masked_select_backward_incompatible_broadcast                       |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_accuracy_masked_select_backward_noncontiguous_inputs                |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_masked_select_backward_errors                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_masked_select_backward_large_integer_values                         |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py                             | test_masked_select_backward_conjugated_grad                              |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                         | test_linalg_matrix_exp                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                         | test_linalg_matrix_exp_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                         | test_linalg_matrix_exp_identity                                          |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                         | test_linalg_matrix_exp_zero                                              |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_channels_last_3d                       |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_tied_maxima                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_unselected_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_expanded_grad                          |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_float64                                |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_with_indices_backward_entry                     |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_large_half_scatter                     |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_public_entry                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                | test_accuracy_max_pool3d_backward_unbatched                              |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim                                                          |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_range_sweep                                              |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_negative_dim_sweep                                       |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_keepdim_shapes                                           |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_ties                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_strided_nonlast_reduction                                |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_even_count_picks_lower_middle                            |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_propagates_nan                                           |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_scalar_input                                             |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_empty_reduction_dim_raises                               |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_empty_but_nonzero_reduction                              |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                         | test_median_dim_named_dim_preserves_names                                |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum                                                             |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_single_side                                        |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_ties                                               |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_nan                                                |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_signed_zero                                        |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_direct_entry                                       |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                            | test_minimum_backward_zero_numel                                         |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_registered_dispatch                                  |      0 |      1 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_backward_real_dispatch                                              |      0 |      1 |       0 |        1 |
| TOTAL                                                            |                                                                          |    670 |      2 |     108 |      780 |
|                         filepath                          |                                 function                                 | passed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_mse_loss_backward.py                           | test_mse_loss_backward                                                   |      1 |       0 |        1 |
| tests/test_mse_loss_backward.py                           | test_mse_loss_backward_scalar_grad                                       |      1 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_with_replacement                                        |      1 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_with_replacement_1                                      |      1 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_does_not_mutate_input                                   |      1 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_without_replacement                                     |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_backward                                                            |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_nan_to_num_fp64_preserves_large_finite_and_tiny_gradients           |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_nan_to_num_complex_autograd_matches_native_rejection                |      1 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_negative_bit_incoming_gradient                                      |      1 |       0 |        1 |
| tests/test_narrow_copy_backward.py                        | test_backward                                                            |      1 |       0 |        1 |
| tests/test_narrow_copy_backward.py                        | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_narrow_copy_backward.py                        | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_narrow_copy_backward.py                        | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_backward                                                            |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_groupnorm_padded_batches                                            |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_hw1_fixed_seed_fp64_derivative                                      |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_hw1_nearly_constant_groups                                          |      1 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_disabled_outputs_launch_no_unused_kernel                            |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy                                                       |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_value_ranges                                          |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_out                                                   |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_out_value_ranges                                      |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_out_resizes_mismatched_buffer                         |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_out_rejects_mismatched_contract                       |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_special_values                                        |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_empty                                                 |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_backward                                              |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_rejects_unsupported_dtypes                            |      1 |       0 |        1 |
| tests/test_neg_view_copy.py                               | test_neg_view_copy_rejects_non_tensor                                    |      1 |       0 |        1 |
| tests/test_nested_sum_backward.py                         | test_nested_sum_backward                                                 |      1 |       0 |        1 |
| tests/test_nested_sum_backward.py                         | test_nested_sum_backward_edge                                            |      1 |       0 |        1 |
| tests/test_nested_sum_backward.py                         | test_nested_sum_backward_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer.py                     | test_nested_view_from_buffer                                             |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer.py                     | test_nested_view_from_buffer_aliasing                                    |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer.py                     | test_nested_view_from_buffer_3d_components                               |      1 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py            | test_new_zeros_with_same_feature_meta                                    |      1 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py            | test_new_zeros_with_same_feature_meta_invalid_batch_dims                 |      1 |       0 |        1 |
| tests/test_nll_loss_forward.py                            | test_nll_loss_forward                                                    |      1 |       0 |        1 |
| tests/test_norm.py                                        | test_norm                                                                |      1 |       0 |        1 |
| tests/test_norm.py                                        | test_norm_scalar                                                         |      1 |       0 |        1 |
| tests/test_norm.py                                        | test_norm_scalaropt_dim                                                  |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_accuracy_not_equal                                                  |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_accuracy_not_equal_scalar                                           |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_float                                                |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_int                                                  |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_bool                                                 |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_broadcast                                            |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_strided_tensor_and_scalar                                 |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_identical                                            |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_spec_float                                         |      1 |       0 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_scalar_spec_int                                           |      1 |       0 |        1 |
| tests/test_operator_discovery.py                          | test_benchmark_op_name_keeps_leading_underscore                          |      1 |       0 |        1 |
| tests/test_operator_discovery.py                          | test_operator_name_selects_tests                                         |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                        | test_pack_padded_sequence                                                |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                        | test_pack_padded_sequence_ragged_lengths                                 |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_registers_operators_to_torch_ops_namespace                          |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_idempotent_multiple_calls                                           |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_silu_and_mul_callable                                               |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_silu_and_mul_with_clamp_callable                                    |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_rms_norm_callable                                                   |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_silu_and_mul_dtypes                                                 |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                            | test_silu_and_mul_shapes                                                 |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse                                                            |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_rcond                                                      |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_batch_above_cuda_grid_y_limit                              |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_empty                                                      |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_rcond_and_rank_deficiency                                  |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_nonfinite                                                  |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_invalid_input                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_autograd                                                   |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_large_multitile_and_moore_penrose                          |      1 |       0 |        1 |
| tests/test_pinverse.py                                    | test_pinverse_non_diagonal_difficult_inputs                              |      1 |       0 |        1 |
| tests/test_poisson.py                                     | test_poisson                                                             |      1 |       0 |        1 |
| tests/test_poisson.py                                     | test_poisson_varying_rates                                               |      1 |       0 |        1 |
| tests/test_poisson.py                                     | test_poisson_large_lambda                                                |      1 |       0 |        1 |
| tests/test_poisson.py                                     | test_poisson_zero_rate                                                   |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_forward                                    |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_no_grad_with_grad_inputs                   |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_optional_affine                            |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_large_normalized_shape                     |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_noncontiguous_fallback                     |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_rejects_mismatched_metadata                |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_rejects_mismatched_device                  |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_validates_normalized_shape                 |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_backward                                   |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_backward_optional_affine                   |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_backward_large_normalized_shape            |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                    | test_post_layer_norm_residual_backward_residual_only                     |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_log_backward                                                 |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_extrema_backward                                             |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_logsumexp_backward                                           |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_logsumexp_backward_scalar                                    |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_logcumsumexp_backward                                        |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_max_unpool_backward                                          |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_lu_unpack_backward                                           |      1 |       0 |        1 |
| tests/test_public_backward_apis.py                        | test_public_logsumexp_backward_scalar_nonfinite                          |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm                                                |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_channels_last                                  |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_empty                                          |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_zero_output_scale                              |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_bad_size                                       |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_bad_dtype                                      |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out                                            |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out_mismatched_qparams                         |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out_resizes                                    |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out_storage_offset                             |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out_empty                                      |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out_wrong_dtype                                |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                        | test_quantized_batch_norm_out_wrong_device                               |      1 |       0 |        1 |
| tests/test_rand_like.py                                   | test_rand_like                                                           |      1 |       0 |        1 |
| tests/test_range.py                                       | test_range                                                               |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward                                           |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_3d                                        |      1 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_nonfinite_contract                                        |      1 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_integer_controls                                          |      1 |       0 |        1 |
| tests/test_remainder_nonfinite.py                         | test_remainder_empty_contract                                            |      1 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                  | test_replication_pad2d_backward                                          |      1 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                  | test_replication_pad2d_backward_grad_input                               |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as                                                           |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_                                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_mismatched_numel                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_broadcastable                                         |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__non_broadcastable                                        |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_empty                                                     |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_contiguous_template                                   |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_spec_shapes                                               |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__spec_shapes                                              |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_broadcast_spec_dtype                                  |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_error_numel_spec                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_valid_numel_spec                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_empty_spec_dtype                                          |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_non_contiguous_spec_dtype                                 |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_spec_model_shapes                                         |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__spec_model_shapes                                        |      1 |       0 |        1 |
| tests/test_resize_as.py                                   | test_resize_as__valid_numel_spec                                         |      1 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu                                                            |      1 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu_direct_wrapper                                             |      1 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu_direct_backward                                            |      1 |       0 |        1 |
| tests/test_rnn_relu.py                                    | test_rnn_relu_large_hidden                                               |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_csc                                                |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_bsc                                                |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_batched                                            |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_wrong_layout                                       |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out                                                |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_resize                                         |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_dtype_mismatch_raises                          |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_large_and_ragged                                   |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_slice_no_clobber                               |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_log_and_dispatch                                   |      1 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_tensor                                                       |      1 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_scalar                                                       |      1 |       0 |        1 |
| tests/test_rshift.py                                      | test_rshift_output_overloads                                             |      1 |       0 |        1 |
| tests/test_scalar_tensor.py                               | test_scalar_tensor                                                       |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm                                                   |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_fp8_core                                          |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_fp8_encodings                                     |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_scale_before_output_cast                          |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                           | test_scaled_grouped_mm_reduction_addressing                              |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scatter_reduce                                                      |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_large_product_cpu64                                                 |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_index_autograd                                                      |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_prepared_fresh_gradients                                            |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_prepared_current_stream_and_hooks                                   |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_prepared_saved_tensor_hook_layout                                   |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scalar_scatter_vjp                                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scalar_scatter_native_unsupported_gradient_shape                    |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scalar_scatter_invalid_dim                                          |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scatter_reduce_large_source_statistics                              |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scatter_reduce_linear_stats_multidimensional_offsets                |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_frozen_larger_source                                                |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_scatter_reduce_padded_columns                                       |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_backward_invalid_column                                             |      1 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                     | test_registered_scatter_reduce_gradient                                  |      1 |       0 |        1 |
| tests/test_selu.py                                        | test_selu                                                                |      1 |       0 |        1 |
| tests/test_selu.py                                        | test_selu_                                                               |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu                                                                |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_                                                               |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_backward                                                       |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_fake_tensor_dispatch                                           |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_fake_dynamic_shape                                             |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_functional_fake_tensor                                         |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_meta_tensor                                                    |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_under_torch_compile                                            |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_under_torch_compile_no_grad_modes                              |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_fake_tensor_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_under_torch_compile_noncontiguous                              |      1 |       0 |        1 |
| tests/test_skip_layer_norm.py                             | test_skip_layernorm                                                      |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d                                                 |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_projection                                      |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_out                                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_dispatch                                        |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_wide_tile_selection                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_unbatched                                       |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_negative_padding                                |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_non_square_geometry                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_strided_input                                   |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_channels_last                                   |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_empty                                           |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_symint_pair                                     |      1 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_error_message                                   |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm                                                                 |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_sparse_pattern                                                  |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_uncoalesced_duplicate_indices                                   |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_explicit_zero_values                                            |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_non_contiguous_mat                                              |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_zero_sized                                                      |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_low_density                                                     |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_scales_with_nnz_not_dense_size                                  |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_device_mismatch                                                 |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_invalid_inputs                                                  |      1 |       0 |        1 |
| tests/test_smm.py                                         | test_smm_edge_cases                                                      |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_softplus_parameters                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_backward_mixed_dtype_contract                                       |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_backward_integral_promotion                                         |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_backward_scalar_precision                                           |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_registered_backward_schema                                          |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_out_partial_overlap                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_softplus_backward.py                           | test_native_out                                                          |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                    | test_sparse_broadcast_to_copy_identity                                   |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                    | test_sparse_broadcast_to_copy_prepend                                    |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                    | test_sparse_broadcast_to_copy_expand_sparse_dim                          |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                    | test_sparse_broadcast_to_copy_uncoalesced                                |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                    | test_sparse_broadcast_to_copy_materialises_fresh_storage                 |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                    | test_sparse_broadcast_to_copy_out                                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py          | test_sparse_compressed_tensor_with_dims                                  |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py          | test_sparse_compressed_tensor_with_dims_zero_nnz                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py          | test_sparse_compressed_tensor_with_dims_fill_matches_validated           |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe                                            |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe_hybrid                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe_dtype                                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe_skips_index_validation                     |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_nonempty                                    |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_empty                                       |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_hybrid_input                                |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_uncoalesced_input                           |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_keeps_old_buffers_intact                    |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_size_mismatch_raises                        |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_non_coo_rejected                            |      1 |       0 |        1 |
| tests/test_sparse_resize_and_clear_.py                    | test_sparse_resize_and_clear_leaf_requires_grad_rejected                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_default                                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_default_empty                                            |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_default_uncoalesced                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dtype                                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim                                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim_all                                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim_dtype                                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim_out                                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim_negative                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim_keeps_structural_zeros                               |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_hybrid_dense_dims                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_uncoalesced_input                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_zero_size_dims                                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_integer_promotion                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_duplicate_dim_raises                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_out_of_range_dim_raises                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dense_input_raises                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_csr_input_raises                                         |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dim_out_dtype_mismatch_raises                            |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_dtype_accumulator_precision                              |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_complex                                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_dispatch_reaches_gems_impl                                          |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_dispatch_covers_every_overload                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                  | test_sparse_sum_uncoalesced_matches_aten                                 |      1 |       0 |        1 |
| tests/test_special_bessel_y1.py                           | test_special_bessel_y1                                                   |      1 |       0 |        1 |
| tests/test_special_bessel_y1.py                           | test_special_bessel_y1_small_int                                         |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_special_erfc                                                        |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_special_erfc_small_int                                              |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc                                                                |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_                                                               |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_byte                                                           |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_int_rejects_inplace                                            |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_value_ranges                                                   |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_params                                                         |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_broadcast                                                      |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_byte_int_dtype_edges                                           |      1 |       0 |        1 |
| tests/test_special_erfc.py                                | test_erfc_special_values                                                 |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_h.py                | test_special_hermite_polynomial_h                                        |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_h.py                | test_special_hermite_polynomial_h_scalar                                 |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_h.py                | test_special_hermite_polynomial_h_out_of_range                           |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_special_x                             |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_n_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_x_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_scalar_float64_precision              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_out                                   |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py                  | test_special_modified_bessel_i0                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py                  | test_special_modified_bessel_i0_out                                      |      1 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round                                                       |      1 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_out                                                   |      1 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_midpoints                                             |      1 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_decimals                                              |      1 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_out_decimals                                          |      1 |       0 |        1 |
| tests/test_special_softmax.py                             | test_special_softmax                                                     |      1 |       0 |        1 |
| tests/test_special_softmax.py                             | test_special_softmax_with_dtype                                          |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy                                                 |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_noncontiguous_input                             |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_strided_input                                   |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_high_rank_noncontiguous                         |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_broadcast_input                                 |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_storage_offset                                  |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_independent_storage                             |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_tail_chunk                                      |      1 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_error_paths                                     |      1 |       0 |        1 |
| tests/test_squeeze_copy.py                                | test_squeeze_copy                                                        |      1 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward                                                        |      1 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_dim                                                    |      1 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_dispatch                                               |      1 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_complex                                                |      1 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_cpu_scope                                              |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward                                                        |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_zero_grad                                              |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_dtype                                                  |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_dispatch                                               |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_scalar_dispatch                                        |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_invalid_dim                                            |      1 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_cpu_scope                                              |      1 |       0 |        1 |
| tests/test_sym_size.py                                    | test_sym_size                                                            |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_fwd                                                      |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_fwd_n1                                                   |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_bwd                                                      |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                        | test_thnn_fused_lstm_cell                                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                        | test_thnn_fused_lstm_cell_with_bias                                      |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_dense_layout                                      |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_cross_dtype_cast                                  |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_ignores_input_metadata                            |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_grad_view                                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_cast_boundaries                                   |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_special_values                                    |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_backward                                          |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_input                                      |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_uncoalesced                                |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_empty_domain                               |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_compressed                                 |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_masked_grad_integer                               |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_masked_grad_dense_input                           |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_rejects_non_tensor_grad                           |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_rejects_invalid_masked_grad                       |      1 |       0 |        1 |
| tests/test_trace_backward.py                              | test_trace_backward                                                      |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward                                           |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_transpose                                 |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_unitriangular                             |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_single_output                             |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_autograd_path                             |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_zero_clone_grad                           |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_noncontiguous                             |      1 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_rejects_nonsquare                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide                                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_broadcast_singleton_axis                                |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_inplace_router_normalization                            |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_                                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_out                                                     |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_scalar                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_scalar_                                          |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_scalar_tensor                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_dispatch                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_inplace_dispatch                                 |      1 |       0 |        1 |
| tests/test_unfold_copy.py                                 | test_unfold_copy                                                         |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_int                                          |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_float                                        |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_edge                                         |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_wide_rows                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_masked_broadcast                                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_index_autograd                                                      |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_fresh_gradients                                            |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_current_stream_and_hooks                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_saved_tensor_hook_layout                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_negative_indices_value_gradients                                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward                                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input                             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_edges                                  |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_resize                      |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_errors                      |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_invalid                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_scale_contract                         |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_deterministic                          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_clamped_scale_cpu_reference            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_channels_last               |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_channels_last_cache_reuse              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_channels_last_cache_reuse   |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_fp64_opmath                            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_nonfinite_cpu_reference                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_extreme_positive_scales                |      1 |       0 |        1 |
| tests/test_upsample_nearest3d.py                          | test_upsample_nearest3d                                                  |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                        | test_upsample_trilinear3d                                                |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args                                     |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_invalid_indices                     |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_batched_invalid_indices             |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_zero_rows_nonzero_nnz               |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_zero_rows_invalid_bounds            |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_int32_overflow                      |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_meta                                |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_invalid_metadata                    |      1 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_dispatch                            |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean                                                            |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_operator_contract_var_mean_partial_precision                        |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_large_partial_precision_and_gradient                       |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_backward_centered_partial_coordinates                      |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_backward_short_center_zero_offset                          |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_operator_contract_var_mean_strided_fp64                             |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_welford_empty_partial_identity                             |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_operator_contract_var_mean_empty_and_scalar                         |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_normalizes_dims                                            |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_host_rejects_invalid_dims                                  |      1 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_host_rejects_unsupported_dtype                             |      1 |       0 |        1 |
| tests/test_view_copy.py                                   | test_view_copy                                                           |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_broadcast                                            |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_large_reduction                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward                                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_closed_form                                          |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_all_true_or_false                                    |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_stride_zero_grad                                     |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_zero_grad                                            |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_empty                                                |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_rejects_non_bool_condition                           |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_inplace_operand                                      |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_forward_backward_reaches_gems                                 |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_forward_only_condition_has_no_grad                            |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_keeps_cpu_autograd                                   |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_same_shape_stride_zero_operand_values                |      1 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_transposed_operand_values                            |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero                                                                |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_                                                               |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_out                                                            |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero__non_contiguous_view                                           |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_is_functional                                                  |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_out_resizes_and_preserves_strided_storage                      |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero__int64_column_slice                                            |      1 |       0 |        1 |
| tests/test_zero.py                                        | test_zero__float32_multi_column_slice                                    |      1 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_with_replacement_input_device_guard                     |      0 |       1 |        1 |
| tests/test_not_equal.py                                   | test_not_equal_spec_fp8                                                  |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_edge                               |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_dynamic                            |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_large_grid                         |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_invalid_padding                    |      0 |       1 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_cancellation                       |      0 |       1 |        1 |
| tests/test_resize_as.py                                   | test_resize_as_spec_fp8                                                  |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_silu_edge_cases                                                     |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_silu_forward_backward_edge                                          |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_forward_contract                                         |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_grid_balance_shapes                                      |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_empty                                                    |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_special_values                                           |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_noncontiguous_uses_common_fallback                       |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_public_path_record                                       |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_inplace_keeps_alias                                      |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_direct_backward_stays_common                             |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_registrar_scope                                          |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_supported_contiguous_uses_single_route                   |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_large_noncontiguous_uses_generic_fallback                |      0 |       1 |        1 |
| tests/test_softplus_backward.py                           | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_special_bessel_y1.py                           | test_special_bessel_y1_rejects_fp8                                       |      0 |       1 |        1 |
| tests/test_special_erfc.py                                | test_special_erfc_float8                                                 |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_fwd_vs_te                                                |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_bwd_vs_te                                                |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_unsupported_fp64                       |      0 |       1 |        1 |
| TOTAL                                                     |                                                                          |    455 |      27 |      482 |
