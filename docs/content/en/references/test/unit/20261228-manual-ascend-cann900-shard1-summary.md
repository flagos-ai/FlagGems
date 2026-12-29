|                           filepath                            |                                  function                                   | passed | skipped | xfailed | SUBTOTAL |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | ------: | ------: | -------: |
| tests/core/test_benchmark_preflight.py                        | test_preflight_runs_candidate_once_per_selected_case                        |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_preflight_without_override_preserves_gems_dispatch                     |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_preflight_failure_cannot_be_recorded_as_passed                         |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_preflight_rejects_legacy_and_empty_case_plans                          |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_preflight_report_replaces_stale_data                                   |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_unknown_or_unexecuted_case_and_all_skip_cannot_pass                    |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_preflight_rejects_conflicting_cli_modes                                |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_profile_still_uses_shared_candidate_resolution                         |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_pytest_profile_plugin_dispatch                                         |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_benchmark_times_reference_and_live_override_separately                 |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_profile_invokes_kernel_returns_false_for_cpu_only                      |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_profile_invokes_kernel_returns_true_for_device_event                   |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_base_without_device_kernel_is_rejected                                 |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_base_with_device_kernel_is_accepted                                    |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_verify_base_invokes_kernel_caches_result                               |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_verify_base_invokes_kernel_caches_failure                              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_benchmark_cannot_claim_an_unused_override                              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_case_invokes_kernel_passes                                |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_case_no_kernel_records_false                              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_all_cases_run_by_default                                  |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_failure_records_error                                     |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_legacy_fallback_invokes_kernel                            |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_legacy_fallback_no_kernel                                 |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_rejects_empty_case_plan                                   |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_session_passes_if_all_operators_have_kernel               |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_session_fails_if_any_operator_has_no_kernel               |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_session_fails_if_no_kernel                                |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_session_fails_if_no_records                               |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_does_not_downgrade_interrupt                              |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                        | test_kernel_check_rejects_conflicting_cli_modes                             |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_benchmark_runs_original_baseline_once                                  |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_backward_reference_uses_original_grad_semantics                        |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_skip_native_is_not_a_pass_or_failure                                   |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_failure_is_not_passed                                        |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_capability_failures_are_recorded_individually_and_later_cases_run      |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_failure_categories_do_not_guess_api_or_dtype_support                   |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_capability_failure_does_not_continue_after_sync_failure                |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_interrupt_propagates_and_leaves_unexecuted_cases             |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_capability_failure_before_invocation_keeps_zero_call_count             |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_source_skip_preserves_node_semantics_and_unexecuted_records            |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_unsupported_custom_runner_cannot_execute_candidate                     |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_conflicting_modes_are_rejected                                         |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_report_replaces_stale_data_and_preserves_case_skips          |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_unknown_case_selection_fails                                 |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness       |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_mode_cannot_run_correctness_pytest                           |      1 |       0 |       0 |        1 |
| tests/core/test_reference_only.py                             | test_reference_only_defaults_to_core_without_changing_normal_defaults       |      1 |       0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_defaults_and_once_only                                |      1 |       0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_explicit_sources_including_empty_are_preserved        |      1 |       0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_manifest_schema_and_wheel_data                        |      1 |       0 |       0 |        1 |
| tests/flagtune/test_model_source.py                           | ModelSourceTests.test_version_preferences_preserved                         |      1 |       0 |       0 |        1 |
| tests/test_Concat.py                                          | test_Concat                                                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual                                                    |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_alias                                              |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_level                                              |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_non_float_dtypes                                   |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_no_active_level                                    |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_shape_mismatch                                     |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_non_contiguous                                     |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_double_dual_rejected                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_dispatch_stability                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_requires_grad_primal                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_reentry_guard_requires_inference_mode              |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_inference_mode                                     |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override             |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                      | test_accuracy__make_dual_registration_wiring                                |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_non_dual                                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_level_ignored_for_non_dual                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_non_contiguous                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_offset_and_expanded                              |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_transposed                                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_dual_level0                                      |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_invalid_level_for_dual                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_dual_level_is_scoped                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_dual_strided                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_requires_grad                                    |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_no_grad_mode                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_inference_tensor                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_mutation_through_view                            |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_mutation_through_tangent                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_dispatch_stability                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_return_structure                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_vf_binding                                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_dual_dtype_behavior                              |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_empty_and_size_one                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                    | test_accuracy__unpack_dual_registry_wiring                                  |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_forward                                   |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_forward_no_indices                        |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_int_output_size                           |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_nan                                       |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_ties                                      |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_all_negative                              |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_mixed_sign                                |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_all_zero                                  |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv                                                                |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_out                                                            |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_backward                                                       |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_backward_registered_dispatch                                   |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_backward_broadcast                                             |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_backward_single_input                                          |      1 |       0 |       0 |        1 |
| tests/test_addr_.py                                           | test_addr_                                                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                            | test_amin                                                                   |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_                                                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_backward                                                          |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_backward_ties                                                     |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_backward_registered_dispatch                                      |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_backward_noncontiguous_and_nan                                    |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                    | test_arange                                                                 |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                    | test_arange_start_dtype_inference                                           |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                    | test_arange_start_float_args_follow_default_dtype                           |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax                                                                 |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_non_inner_padding                                               |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                          | test_ascend_core_count_is_cached_per_tensor_device                          |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                          | test_ascend_core_count_uses_runtime_for_an_unindexed_device                 |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                          | test_ascend_core_count_keeps_the_callers_fallback                           |      1 |       0 |       0 |        1 |
| tests/test_atleast_1d.py                                      | test_atleast_1d                                                             |      1 |       0 |       0 |        1 |
| tests/test_atleast_1d.py                                      | test_atleast_1d_nan_inf                                                     |      1 |       0 |       0 |        1 |
| tests/test_bartlett_window.py                                 | test_bartlett_window                                                        |      1 |       0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py               | test_batch_norm_with_update_functional                                      |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                   | test_binary_cross_entropy_backward                                          |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                   | test_binary_cross_entropy_backward_weighted                                 |      1 |       0 |       0 |        1 |
| tests/test_bitwise_not.py                                     | test_bitwise_not                                                            |      1 |       0 |       0 |        1 |
| tests/test_bitwise_not.py                                     | test_bitwise_not_                                                           |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor                                                     |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor_extremes                                            |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor_                                                    |      1 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                              | test_bitwise_xor_tensor__extremes                                           |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char                                                              |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char_strided                                                      |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char_fractional                                                   |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char_requires_grad                                                |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char_integer_limits                                               |      1 |       0 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char_negative_view                                                |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_csc                                         |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_csc_batched                                 |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_bsc                                         |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_strided_ccol_1d                             |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                      |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_empty                                       |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_zero_columns                                |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_input_not_mutated                           |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_rejects_non_column_compressed               |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_coo_falls_through_to_native                 |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_dtype_of_index_storage                      |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_dispatch_stability                          |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_out_device_mismatch                         |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_out_writes_and_returns_out                  |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_out_resizes                                 |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_out_dtype_mismatch                          |      1 |       0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                               | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed           |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle.py                                 | test_channel_shuffle                                                        |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                              | test_clamp_min_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                              | test_clamp_min_backward_expanded_grad                                       |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                              | test_clamp_min_backward_noncontiguous_input                                 |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                              | test_clamp_min_backward_nan_and_boundary                                    |      1 |       0 |       0 |        1 |
| tests/test_clamp_min_backward.py                              | test_clamp_min_backward_rounded_bound                                       |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_csr                                               |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_bsr                                               |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_mutation_through_view                             |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_unsupported_layouts                               |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_dispatch_stability                                |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_dispatch_sentinel                                 |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_int32_indices                                     |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_batched                                           |      1 |       0 |       0 |        1 |
| tests/test_col_indices.py                                     | test_accuracy_col_indices_empty_csr                                         |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                       | test_conv_depthwise2d_backward_fp32                                         |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                       | test_conv_depthwise2d_backward_half                                         |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                       | test_conv_depthwise2d_backward_non_contiguous                               |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo                                        |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_flags                                  |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_empty                                  |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_strided_inputs                         |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_out                                    |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_zero_dim                       |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch                  |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch                 |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype              |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_positional_flags               |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type              |      1 |       0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py                 | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch             |      1 |       0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                           | test_cosine_embedding_loss                                                  |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_posdim                                                   |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_posdim_with_nan                                          |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_posdim_bool                                              |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_negdim                                                   |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_negdim_with_nan                                          |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_negdim_bool                                              |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                                   | test_cummax_helper_dim0                                                     |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad                                                                |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_                                                               |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_out                                                            |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_out_byte                                                       |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_value_ranges                                                   |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad__value_ranges                                                  |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_out_value_ranges                                               |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_params                                                         |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_out_params                                                     |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_broadcast                                                      |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_byte                                                           |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy                                                          |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_int                                                      |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_low_precision                                            |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_empty                                                    |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_single_element                                           |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_value_ranges                                             |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_params                                                   |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_broadcast                                                |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_ascend_strided_copy                                      |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_ascend_storage_word_views                                |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                                   | test_diagonal_copy_ascend_grid_stride                                       |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                            | test_accuracy_dimV_coo                                                      |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                            | test_accuracy_dimV_matches_indices_formula                                  |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                            | test_accuracy_dimV_unsupported_layouts_raise                                |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                            | test_accuracy_dimV_dispatch_stability                                       |      1 |       0 |       0 |        1 |
| tests/test_dropout_.py                                        | test_dropout_                                                               |      1 |       0 |       0 |        1 |
| tests/test_dropout_.py                                        | test_dropout__noop                                                          |      1 |       0 |       0 |        1 |
| tests/test_embedding.py                                       | test_embedding                                                              |      1 |       0 |       0 |        1 |
| tests/test_embedding.py                                       | test_embedding_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_matches_reference                                 |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_long_bags                                         |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_invalid_indices                                   |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_fp32_coefficients                                 |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_direct_table_operand                              |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_column_major_grad_output                          |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_noncontiguous_inputs                              |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                            | test_embedding_spmdm_grad_validation                                        |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist.py                                  | test_euclidean_dist                                                         |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py      | test_fake_quantize_learnable_per_channel_affine                             |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py      | test_fake_quantize_learnable_per_channel_affine_grad_factor                 |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py       | test_accuracy_fake_quantize_per_tensor_affine_cachemask                     |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py       | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries          |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py       | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out                 |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py       | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous       |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py       | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty               |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py       | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams              |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_tensor                                              |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_tensor_noncontiguous_and_special_values             |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_alternating_views                            |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar                                              |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_dynamic_layout                               |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_special_values                               |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_double_input                                 |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_unaligned_tail                               |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_complex                                      |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_negative_view                                |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor                                              |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor_dynamic_layout                               |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor_real_special_values                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor_wide_exponent                                |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor_negative_view                                |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor_double_endpoints                             |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_tensor_out                                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_scalar_out                                          |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_tensor_tensor_out_noncontiguous                            |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_out_rejects_non_double_output                              |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_tensor_scalar_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_scalar_tensor_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_out_storage_and_errors                                     |      1 |       0 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_out_inference_mode                                         |      1 |       0 |       0 |        1 |
| tests/test_foreach_copy_.py                                   | test_foreach_copy_compiled_read_after_write                                 |      1 |       0 |       0 |        1 |
| tests/test_foreach_copy_.py                                   | test_foreach_copy_compiled_return_contract                                  |      1 |       0 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py                  | test_accuracy_fractional_max_pool3d_backward                                |      1 |       0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam                                                             |      1 |       0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_                                                            |      1 |       0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_amsgrad_history                                             |      1 |       0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_grad_scale                                                  |      1 |       0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_preserves_inputs_with_grad_scale                            |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm                                                         |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_no_weight                                               |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_aten_dispatch                                           |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward                                                |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward_multidim                                       |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_multidim_autograd                                       |      1 |       0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward_no_weight                                      |      1 |       0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu                                                                    |      1 |       0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu_large_last_dim                                                     |      1 |       0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_native_group_norm                                                      |      1 |       0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_group_norm                                                             |      1 |       0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_group_norm_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window                                                         |      1 |       0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic                                                |      1 |       0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha                                          |      1 |       0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha_beta                                     |      1 |       0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh_                                                              |      1 |       0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__explicit                                                     |      1 |       0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__special_values                                               |      1 |       0 |       0 |        1 |
| tests/test_histc_backward.py                                  | test_histc_nondifferentiable                                                |      1 |       0 |       0 |        1 |
| tests/test_igamma_backward.py                                 | test_igamma_backward                                                        |      1 |       0 |       0 |        1 |
| tests/test_index_copy.py                                      | test_index_copy_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward                                |      1 |       0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_int16                          |      1 |       0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_broadcast                      |      1 |       0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_large_grad                     |      1 |       0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_is_all_true                                                            |      1 |       0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_accuracy_is_all_true_empty                                             |      1 |       0 |       0 |        1 |
| tests/test_isneginf.py                                        | test_isneginf                                                               |      1 |       0 |       0 |        1 |
| tests/test_isneginf.py                                        | test_isneginf_out                                                           |      1 |       0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss                                                                |      1 |       0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_int_reduction                                                  |      1 |       0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_broadcast                                                      |      1 |       0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_empty                                                          |      1 |       0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_functional                                                     |      1 |       0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_invalid_reduction                                              |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                           | test_less_                                                                  |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                           | test_less_scalar_                                                           |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                           | test_less__low_precision                                                    |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                           | test_less_scalar__low_precision                                             |      1 |       0 |       0 |        1 |
| tests/test_linalg_householder_product.py                      | test_linalg_householder_product                                             |      1 |       0 |       0 |        1 |
| tests/test_linalg_householder_product.py                      | test_linalg_householder_product_batched                                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu.py                                       | test_linalg_lu                                                              |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu.py                                       | test_linalg_lu_out                                                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_edge                                                                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_1d_rejected                                                            |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_same_dim_rejected                                                      |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_unsupported_ord_rejected                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_out                                                                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_solve.py                                    | test_linalg_solve                                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_solve.py                                    | test_linalg_solve_batched                                                   |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward                                                        |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_grad_input_only                                        |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_grad_weight_only                                       |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_grad_bias_only                                         |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                      | test_log_normal                                                             |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                      | test_log_normal_params                                                      |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                      | test_log_normal_moments                                                     |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                      | test_log_normal_moments_large_std                                           |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                      | test_log_normal_large_shapes                                                |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp                                                           |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_out                                                       |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_autograd_chain                                   |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_non_contiguous                                   |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_negative_and_middle_dim                          |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_wide_range                                       |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_zero_length                                      |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_scalar_input                                     |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_use_gems_entry                                   |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_operator_contract_logcumsumexp_stable_prefix                           |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_operator_contract_logcumsumexp_prefix_max_across_tiles                 |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_operator_contract_logcumsumexp_long_strided_out                        |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_review_logcumsumexp_out_dtype_guard                                    |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_review_logcumsumexp_public_out_stride                                  |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_review_logcumsumexp_public_out_scalar_empty                            |      1 |       0 |       0 |        1 |
| tests/test_logit_backward.py                                  | test_logit_backward                                                         |      1 |       0 |       0 |        1 |
| tests/test_logit_backward.py                                  | test_logit_backward_eps                                                     |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                              | test_mT                                                                     |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                              | test_mT_noncontiguous                                                       |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                              | test_mT_shares_storage                                                      |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                              | test_mT_autograd                                                            |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                              | test_mT_rank1_raises                                                        |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                         | test_masked_softmax_backward                                                |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                    | test_matrix_power                                                           |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                    | test_matrix_power_negative                                                  |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                    | test_matrix_power_out                                                       |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                    | test_matrix_power_small_k                                                   |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm                                                                     |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_broadcast_stride_zero                                               |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_out_vllm_tma_column_major_weight                                    |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_self_transpose                                                      |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_out_self_transpose                                                  |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_large_shapes                                                 |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_transposed_inputs_and_k_tails                                |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_large_shape_entrypoints                                      |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_empty                                                 |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_out_resize                                            |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_capped_routes                                         |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_narrow_real_core_dim                                  |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_panel_loops                                           |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_broadcast_materialize                                 |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_specialized_launch_cap                                |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_review_out_validation                                        |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_dense_nt_out                                                        |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_ascend_nt_over_launch_cap                                           |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_empty_inner_dimension                                               |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_out_empty_inner_dimension                                           |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_out_preserves_selected_storage                                      |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_out_rejects_incompatible_dtype                                      |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_out_rejects_invalid_metadata_before_write                           |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_preserves_keyword_arguments                                         |      1 |       0 |       0 |        1 |
| tests/test_mse_loss.py                                        | test_mse_loss                                                               |      1 |       0 |       0 |        1 |
| tests/test_mvlgamma_.py                                       | test_special_multigammaln                                                   |      1 |       0 |       0 |        1 |
| tests/test_mvlgamma_.py                                       | test_mvlgamma_                                                              |      1 |       0 |       0 |        1 |
| tests/test_native_batch_norm_backward_masks.py                | test_batch_norm_backward_stats_and_output_mask                              |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward                                                               |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_dispatch_and_compute                                                   |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_saved_hooks_and_fresh_data                                             |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_negative_contiguous_gradients_with_storage_offsets                     |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_forward_and_backward_match_native_zero_sign_and_nan_bits               |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward_has_gradient_with_respect_to_incoming_gradient                |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_fake_tensor_never_reads_storage                                    |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_functionalization_preserves_inplace_update                         |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_direct_meta_metadata_and_gradient                                  |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_keeps_higher_order_gradient                                  |      1 |       0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_without_block_pointer_api                                          |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_nested_tensor_from_tensor_list                                         |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_dispatch_reaches_gems_impl                                             |      1 |       0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta                                       |      1 |       0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta_invalid_batch_dims                    |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_plain                                                          |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_hybrid                                                         |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_matches_values_formula                                             |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_empty                                                              |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_single_entry                                                       |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_uncoalesced                                                        |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_zero_values_still_count                                            |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_layouts                                                 |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_batched                                                 |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_zero_nnz                                                |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dense_raises                                                       |      1 |       0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dispatch_stability                                                 |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_backward                                                               |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_dispatch_and_compute                                                   |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_saved_hooks_and_fresh_data                                             |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradient_ownership                                                |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_tensor_parameter_dtype_and_zero_derivative                             |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_mixed_tensor_parameter_output_dtype                                    |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_derivatives_are_fresh_and_outputs_do_not_alias                    |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_have_dense_writable_storage                             |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_inference_does_not_prepare_backward                                    |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_on_active_backend_stream                                |      1 |       0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_normal_input_mutation                                                  |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T                                                                |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_shares_storage                                                 |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_low_rank_distinct_object                                       |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_noncontiguous                                                  |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_strided_and_expanded                                           |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_autograd                                                       |      1 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_rejects_non_tensor                                             |      1 |       0 |       0 |        1 |
| tests/test_outer.py                                           | test_outer                                                                  |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_registers_operators_to_torch_ops_namespace                             |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_idempotent_multiple_calls                                              |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_callable                                                  |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_with_clamp_callable                                       |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_rms_norm_callable                                                      |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_dtypes                                                    |      1 |       0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_shapes                                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_with_non_tensor_input                                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num1                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num2                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num3                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_output_num                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_missing_input_info                                     |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_tensor_inputs1                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_tensor_inputs2                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_outputs1                                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_outputs2                                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_illegal_dtypes                                         |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_multiple_outputs                                       |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_without_non_tensor_args                               |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_non_tensor_args                                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiple_outputs                                 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting                                     |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting2                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_predefined_out                                   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out1                             |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out2                             |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_bool_input_and_output                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation                                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer                                        |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_expand                                 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_different_stride_order                           |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_gsl                                                   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_0d_task                                               |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_unary                                 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_binary                                |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multithread                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_real_inputs_bypass                                             |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_forward                                       |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_no_grad_with_grad_inputs                      |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_optional_affine                               |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_large_normalized_shape                        |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_noncontiguous_fallback                        |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_metadata                   |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_device                     |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_validates_normalized_shape                    |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward                                      |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_optional_affine                      |      1 |       0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_residual_only                        |      1 |       0 |       0 |        1 |
| tests/test_randint_like.py                                    | test_randint_like                                                           |      1 |       0 |       0 |        1 |
| tests/test_real.py                                            | test_real_uses_flag_gems_view_path                                          |      1 |       0 |       0 |        1 |
| tests/test_real.py                                            | test_real_complex_view_semantics                                            |      1 |       0 |       0 |        1 |
| tests/test_real.py                                            | test_real_noncontiguous_complex_view                                        |      1 |       0 |       0 |        1 |
| tests/test_real.py                                            | test_real_non_complex_returns_input                                         |      1 |       0 |       0 |        1 |
| tests/test_real.py                                            | test_real_float8_returns_input                                              |      1 |       0 |       0 |        1 |
| tests/test_real.py                                            | test_real_conjugate_view_version_tracking                                   |      1 |       0 |       0 |        1 |
| tests/test_reglu.py                                           | test_reglu                                                                  |      1 |       0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                             |      1 |       0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch                  |      1 |       0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options              |      1 |       0 |       0 |        1 |
| tests/test_resize_output.py                                   | test_resize_output                                                          |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_forward_modes                                                 |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_comprehensive_forward_shapes                                  |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_large_hidden                                                  |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_dropout_one                                                   |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data                                                          |      1 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data_dispatch                                                 |      1 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu_                                                                 |      1 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__custom_bounds                                                   |      1 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__inplace                                                         |      1 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__training                                                        |      1 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__non_contiguous                                                  |      1 |       0 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                                  | test_accuracy_rwkv_kafusion                                                 |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                        |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_vjp                                                                    |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_registered_forward_backward                                            |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_index_autograd                                                         |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_fresh_gradients                                               |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_saved_tensor_hook_layout                                      |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_vjp                                                     |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_native_unsupported_gradient_shape                       |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_invalid_dim                                             |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_supplied_gradient                                              |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_repeated_destinations_vjp                                      |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_indices                                                |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_transposed_scatter_layout                                              |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_frozen_larger_source                                                   |      1 |       0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_shape                                                  |      1 |       0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter                                                         |      1 |       0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter_with_self_overlapping_input                             |      1 |       0 |       0 |        1 |
| tests/test_signbit.py                                         | test_signbit                                                                |      1 |       0 |       0 |        1 |
| tests/test_signbit.py                                         | test_signbit_out                                                            |      1 |       0 |       0 |        1 |
| tests/kunlunxin/test_linalg_svd_backward_kunlunxin.py         | test_accuracy_linalg_svd_backward_kunlunxin_tile_limit                      |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                       | test_act_quant_triton                                                       |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_backward_fused_kernel_count                                    |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                         | test_addcdiv_backward_fp64_denominator                                      |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_fp8_full_reduction                                                |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                            | test_amin__fp8_full_reduction                                               |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                            | test_amin_backward_single_kernel                                            |      0 |       1 |       0 |        1 |
| tests/test_arange_start.py                                    | test_arange_start_const_runs_bitwise                                        |      0 |       1 |       0 |        1 |
| tests/test_arange_start.py                                    | test_arange_start_index_path_bitwise                                        |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_all_nan_full_vocab                                              |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_all_nan_mid_vocab                                               |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_partial_nan_is_in_range                                         |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_small_n_all_nan_is_in_range                                     |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_metax_wide_last_dim                                             |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                          | test_argmax_metax_wide_fallback                                             |      0 |       1 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py               | test_batch_norm_with_update_functional_no_running_stats                     |      0 |       1 |       0 |        1 |
| tests/test_cast_Char.py                                       | test_cast_Char_complex                                                      |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                       | test_conj_copy                                                              |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                       | test_conj_copy_out                                                          |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                       | test_conj_copy_with_conj_bit                                                |      0 |       1 |       0 |        1 |
| tests/test_copy_.py                                           | test_hopper_plane_copy                                                      |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator                                            |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_identity                                   |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_out                                        |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_non_contiguous                             |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_fp64_precision                             |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_out_resizes                                |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_out_non_contiguous                         |      0 |       1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                     | test_cudnn_affine_grid_generator_out_rejects                                |      0 |       1 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_fp8                                                            |      0 |       1 |       0 |        1 |
| tests/test_deg2rad.py                                         | test_deg2rad_fp64_scale                                                     |      0 |       1 |       0 |        1 |
| tests/test_embedding.py                                       | test_evas_embedding_row_shards                                              |      0 |       1 |       0 |        1 |
| tests/test_embedding.py                                       | test_embedding_dense_backward                                               |      0 |       1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py      | test_fake_quantize_learnable_per_channel_affine_transposed                  |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                      | test_fill_mem_eff_dropout_mask_                                             |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                      | test_fill_mem_eff_dropout_mask__value_range                                 |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                      | test_fill_mem_eff_dropout_mask__inplace                                     |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                     | test_float_power_scalar_tensor_out                                          |      0 |       1 |       0 |        1 |
| tests/test_foreach_copy_.py                                   | test_foreach_copy_compiled_rechecks_shared_storage                          |      0 |       1 |       0 |        1 |
| tests/test_foreach_copy_.py                                   | test_foreach_copy_musa_wide_group_contract                                  |      0 |       1 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__unsupported_dtype                                            |      0 |       1 |       0 |        1 |
| tests/test_hygon_flash_dropout.py                             | test_hygon_native_dropout_backward                                          |      0 |       1 |       0 |        1 |
| tests/test_hygon_flash_dropout.py                             | test_hygon_dropout_capability_guards                                        |      0 |       1 |       0 |        1 |
| tests/test_less_.py                                           | test_less__fp8_rejected                                                     |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum                                                         |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_dtype_and_public_api                                    |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_integer_input_with_float_dtype                          |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_complex                                                 |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_empty                                                   |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_noncontiguous                                           |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_scalar                                                  |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_special_values                                          |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                                  | test_linalg__powsum_invalid_dim                                             |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_2d                                                                     |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_2d_keepdim                                                             |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_batch                                                                  |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_batch_nondefault_dim                                                   |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_dtype_param                                                            |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                              | test_large                                                                  |      0 |       1 |       0 |        1 |
| tests/test_linear_backward.py                                 | test_linear_backward_aligned                                                |      0 |       1 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_backward_registered_metax                                 |      0 |       1 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_logcumsumexp_metax_cross_tile_prefix                                   |      0 |       1 |       0 |        1 |
| tests/test_logcumsumexp.py                                    | test_kunlun_logcumsumexp_out_alias_and_invalid_dim                          |      0 |       1 |       0 |        1 |
| tests/test_metax_index_put_large_stride.py                    | test_index_put_large_paged_stride_and_graph                                 |      0 |       1 |       0 |        1 |
| tests/test_metax_index_put_large_stride.py                    | test_index_put_transposed_and_accumulate                                    |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_metax_mm_masked_fp32_partial_pruning                                   |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_streamk_low_precision_partial_accumulation                          |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_kernel_general_host_tma_vllm_column_major_weight_compile_error      |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_evas_small_batch_mm_graph_replay                                       |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_backward                                                            |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_backward_entry                                                      |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_backward_autograd                                                   |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_backward_selectable_path                                            |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_backward_cached_geometry_uses_current_strides                       |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                              | test_mm_backward_launches_flag_gems_kernels                                 |      0 |       1 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_nondefault_stream                                                      |      0 |       1 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_operator_registration                                        |      0 |       1 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_compiled_cuda_graph_replays_new_values                             |      0 |       1 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_nan_payloads_and_signaling_bits                                    |      0 |       1 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_nondefault_stream                                                      |      0 |       1 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_lazy_conj_bit_forwarded                                        |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_int64_index                                           |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiprocess                                     |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_tensor                                      |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_scalar                                      |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_broadcast                                          |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_mixed_real_complex                                 |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_tensor                                            |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_scalar                                            |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_broadcast                                                |      0 |       1 |       0 |        1 |
| tests/test_real.py                                            | test_real_autograd_view_relation                                            |      0 |       1 |       0 |        1 |
| tests/test_real.py                                            | test_real_conjugate_nonleaf_inplace_view_replay                             |      0 |       1 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_current_stream_and_hooks                                      |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                             | test_accuracy_adaptive_max_pool3d_empty_output                              |      0 |       0 |       1 |        1 |
| TOTAL                                                         |                                                                             |    529 |      93 |       1 |      623 |
|                   filepath                    |                          function                           | passed | skipped | SUBTOTAL |
| --------------------------------------------- | ----------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_skip_layer_norm.py                 | test_skip_layernorm                                         |      1 |       0 |        1 |
| tests/test_slow_conv_transpose2d_backward.py  | test_slow_conv_transpose2d_backward                         |      1 |       0 |        1 |
| tests/test_softshrink.py                      | test_softshrink                                             |      1 |       0 |        1 |
| tests/test_softshrink.py                      | test_softshrink_out                                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py | test_sparse_compressed_tensor_unsafe                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py | test_sparse_compressed_tensor_unsafe_requires_layout        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py | test_sparse_compressed_tensor_unsafe_skips_index_validation |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py            | test_sparse_sampled_addmm                                   |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py            | test_sparse_sampled_addmm_large                             |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py            | test_sparse_sampled_addmm_out                               |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py  | test_special_chebyshev_polynomial_u_guard_scalar            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py  | test_special_chebyshev_polynomial_u_guard_tensor            |      1 |       0 |        1 |
| tests/test_special_expm1.py                   | test_accuracy_special_expm1                                 |      1 |       0 |        1 |
| tests/test_special_i1e.py                     | test_special_i1e                                            |      1 |       0 |        1 |
| tests/test_special_i1e.py                     | test_special_i1e_out                                        |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py      | test_special_modified_bessel_i0                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py      | test_special_modified_bessel_i0_out                         |      1 |       0 |        1 |
| tests/test_special_softmax.py                 | test_special_softmax                                        |      1 |       0 |        1 |
| tests/test_special_softmax.py                 | test_special_softmax_with_dtype                             |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py            | test_config_round_trip                                      |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py            | test_benchmark_round_trip                                   |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py            | test_reload_existing_db_via_automap                         |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py            | test_blob_mode_round_trip                                   |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py             | test_standard_gamma_grad                                    |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py             | test_standard_gamma_grad_near_mode                          |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py             | test_standard_gamma_grad_away_from_mode                     |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py             | test_standard_gamma_grad_small_output                       |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py             | test_standard_gamma_grad_mismatched_dtype_raises            |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py             | test_standard_gamma_grad_integer_dtype_raises               |      1 |       0 |        1 |
| tests/test_sum_to_size.py                     | test_sum_to_size                                            |      1 |       0 |        1 |
| tests/test_sum_to_size.py                     | test_sum_to_size_extreme                                    |      1 |       0 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim                                         |      1 |       0 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim_dtypes                                  |      1 |       0 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim_none                                    |      1 |       0 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim_noncontiguous                           |      1 |       0 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim_out                                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d                                            |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_kernel_padding_stride                      |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_without_bias                               |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_default_bias                               |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_int_kernel_and_defaults                    |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_empty                                      |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_noncontiguous_input                        |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_does_not_mutate_operands                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_rejects_unsupported_dtype                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_rejects_non_tensor_weight                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_rejects_rank3_weight                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                     | test_thnn_conv2d_rejects_cin_mismatch                       |      1 |       0 |        1 |
| tests/test_toolchain_compat_ascend.py         | test_emitter_that_already_pins_is_left_alone                |      1 |       0 |        1 |
| tests/test_toolchain_compat_ascend.py         | test_changed_emitter_signature_is_left_alone                |      1 |       0 |        1 |
| tests/test_toolchain_compat_ascend.py         | test_tool_without_version_flag_is_not_shimmed               |      1 |       0 |        1 |
| tests/test_toolchain_compat_ascend.py         | test_pin_emits_compat_bytecode_version                      |      1 |       0 |        1 |
| tests/test_toolchain_compat_ascend.py         | test_pin_dumps_bytecode_when_debug_enabled                  |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward                                          |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_noncontiguous                            |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_strided_batch_single_launch              |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_empty                                    |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_rejects_low_rank                         |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_forward_only_override                    |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_wired_into_autograd                      |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_wired_into_autograd_diagonal             |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_keeps_cpu_autograd                       |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_grid_decomposition                       |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_large_batch_launch                       |      1 |       0 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_capped_grid                              |      1 |       0 |        1 |
| tests/test_trunc_divide.py                    | test_trunc_div                                              |      1 |       0 |        1 |
| tests/test_trunc_divide.py                    | test_trunc_divide_                                          |      1 |       0 |        1 |
| tests/test_trunc_divide.py                    | test_trunc_divide_scalar_scalar                             |      1 |       0 |        1 |
| tests/test_trunc_divide.py                    | test_trunc_divide_tensor_int                                |      1 |       0 |        1 |
| tests/test_trunc_divide.py                    | test_trunc_divide_tensor_scalar_int                         |      1 |       0 |        1 |
| tests/test_trunc_divide.py                    | test_trunc_div_scalar_tensor_int                            |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward                                       |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_end_to_end                            |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_expanded_grad                         |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_empty                                 |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_odd_lengths_direct                    |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_rng_contract                          |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_version_counter                       |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_inplace_on_clone                      |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_rejected_call_preserves_data          |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_rejected_call_does_not_advance_rng    |      1 |       0 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_version_increments_exactly_once       |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_vjp                                                    |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_registered_forward_backward                            |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_index_values_broadcast                                 |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_broadcast_scalar_cancellation                          |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_index_autograd                                         |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_prepared_fresh_gradients                               |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_prepared_saved_tensor_hook_layout                      |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_cpu_column_indices                                     |      1 |       0 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_saved_index_versions                                   |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py             | test_upsample_bilinear2d                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest3d.py              | test_upsample_nearest3d                                     |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy                                            |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_out                                        |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_values_view                                |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_out_into_offset_buffer                     |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_out_into_strided_view                      |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_special_values                             |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_out_special_values                         |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_backward                                   |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_rejects_dense_input                        |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_rejects_non_tensor_input                   |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_out_rejects_mismatched_dtype               |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test__values_copy                                           |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test__values_copy_empty                                     |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test__values_copy_out                                       |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_noncontiguous_stored_values                |      1 |       0 |        1 |
| tests/test_values_copy.py                     | test_values_copy_out_noncontiguous_stored_values            |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward                                         |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_broadcast                               |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_grad_self_is_reduced                    |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_mixed_dtype                             |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_zero_self_and_grad                      |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_zero_other_grad_other                   |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_noncontiguous                           |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_broadcast_strided                       |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_rejects_wrong_grad_shape                |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_empty                                   |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_registered_dispatch                     |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_unit_grad                               |      1 |       0 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_keeps_cpu_autograd                      |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py | test_sparse_compressed_tensor_unsafe_dtype                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py  | test_special_chebyshev_polynomial_u                         |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py  | test_special_chebyshev_polynomial_u_small_int               |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py  | test_special_chebyshev_polynomial_u_rejects_fp8             |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py  | test_special_chebyshev_polynomial_u_tensor_n                |      0 |       1 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim_large                                   |      0 |       1 |        1 |
| tests/test_take_along_dim.py                  | test_take_along_dim_large_transposed                        |      0 |       1 |        1 |
| tests/test_tril_backward.py                   | test_tril_backward_non_current_device                       |      0 |       1 |        1 |
| tests/test_uniform_backward.py                | test_uniform_backward_kernel_ran                            |      0 |       1 |        1 |
| tests/test_unsafe_index_put_backward.py       | test_prepared_current_stream_and_hooks                      |      0 |       1 |        1 |
| tests/test_values_copy.py                     | test_values_copy_rejects_vendor_unsupported_layout          |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy                          |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_dtype_mapping            |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_values                   |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_noncontiguous_batch      |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_transposed               |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_high_rank_noncontiguous  |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_expanded                 |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_storage_offset           |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_independent_storage      |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_empty                    |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py            | test_accuracy_view_as_complex_copy_error_paths              |      0 |       1 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_mixed_precision                         |      0 |       1 |        1 |
| tests/test_xlogy_backward.py                  | test_xlogy_backward_fp64_precision                          |      0 |       1 |        1 |
| TOTAL                                         |                                                             |    123 |      24 |      147 |
