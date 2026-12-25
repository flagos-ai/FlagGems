|                         filepath                          |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_benchmark_preflight.py                    | test_preflight_runs_candidate_once_per_selected_case                      |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_preflight_without_override_preserves_gems_dispatch                   |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_preflight_failure_cannot_be_recorded_as_passed                       |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_preflight_rejects_legacy_and_empty_case_plans                        |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_preflight_report_replaces_stale_data                                 |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_unknown_or_unexecuted_case_and_all_skip_cannot_pass                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_preflight_rejects_conflicting_cli_modes                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_profile_still_uses_shared_candidate_resolution                       |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_pytest_profile_plugin_dispatch                                       |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_benchmark_times_reference_and_live_override_separately               |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_profile_invokes_kernel_returns_false_for_cpu_only                    |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_profile_invokes_kernel_returns_true_for_device_event                 |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_base_without_device_kernel_is_rejected                               |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_base_with_device_kernel_is_accepted                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_verify_base_invokes_kernel_caches_result                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_verify_base_invokes_kernel_caches_failure                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_benchmark_cannot_claim_an_unused_override                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_case_invokes_kernel_passes                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_case_no_kernel_records_false                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_all_cases_run_by_default                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_failure_records_error                                   |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_legacy_fallback_invokes_kernel                          |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_legacy_fallback_no_kernel                               |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_rejects_empty_case_plan                                 |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_session_passes_if_all_operators_have_kernel             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_session_fails_if_any_operator_has_no_kernel             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_session_fails_if_no_kernel                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_session_fails_if_no_records                             |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_does_not_downgrade_interrupt                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                    | test_kernel_check_rejects_conflicting_cli_modes                           |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_benchmark_runs_original_baseline_once                                |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_backward_reference_uses_original_grad_semantics                      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_skip_native_is_not_a_pass_or_failure                                 |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_reference_failure_is_not_passed                                      |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_capability_failures_are_recorded_individually_and_later_cases_run    |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_failure_categories_do_not_guess_api_or_dtype_support                 |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_capability_failure_does_not_continue_after_sync_failure              |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_reference_interrupt_propagates_and_leaves_unexecuted_cases           |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_capability_failure_before_invocation_keeps_zero_call_count           |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_source_skip_preserves_node_semantics_and_unexecuted_records          |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_unsupported_custom_runner_cannot_execute_candidate                   |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_conflicting_modes_are_rejected                                       |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_reference_report_replaces_stale_data_and_preserves_case_skips        |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_reference_unknown_case_selection_fails                               |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness     |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_reference_mode_cannot_run_correctness_pytest                         |      1 |      0 |       0 |        1 |
| tests/core/test_reference_only.py                         | test_reference_only_defaults_to_core_without_changing_normal_defaults     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                       | ModelSourceTests.test_defaults_and_once_only                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                       | ModelSourceTests.test_explicit_sources_including_empty_are_preserved      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                       | ModelSourceTests.test_manifest_schema_and_wheel_data                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_model_source.py                       | ModelSourceTests.test_version_preferences_preserved                       |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                           | test_addmm_activation                                                     |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                           | test_addmm_activation_out                                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                    | test__saturate_weight_to_fp16                                             |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                    | test__saturate_weight_to_fp16_extreme_values                              |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                    | test__saturate_weight_to_fp16_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                    | test__saturate_weight_to_fp16_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                              | test_gems_log_prefix                                                      |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                              | test_gems_log_logger                                                      |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py                | test_adaptive_avg_pool3d_backward_grad_input                              |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                   | test_add_relu__tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                      | test_addmm_                                                               |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy                                                           |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_out_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                  | test_alias_copy_low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                  | test_and_tensor                                                           |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                  | test_and_tensor_bool                                                      |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                  | test_and_tensor_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                  | test_and_tensor_dtype_boundaries                                          |      1 |      0 |       0 |        1 |
| tests/test_archsinh.py                                    | test_arcsinh_                                                             |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                               | test_w4a8_g128_packer_rejects_invalid_contracts                           |      1 |      0 |       0 |        1 |
| tests/test_atan2_.py                                      | test_atan2_                                                               |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                  | test_avg_pool1d                                                           |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                  | test_avg_pool1d_default_stride                                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py         | test_batch_norm_gather_stats_with_counts                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                          | test_bitwise_and_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                        | test_bitwise_right_shift_                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                        | test_bitwise_right_shift__shapes                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                        | test_bitwise_right_shift__ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                        | test_bitwise_right_shift__counts                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                        | test_bitwise_right_shift__broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                        | test_bitwise_right_shift__bools                                           |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize                                                            |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_right                                                      |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_int32                                                      |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_boundary_cases                                             |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                                   | test_bucketize_noncontiguous_input                                        |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                  | test_cast_Short                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                  | test_cast_Short_complex_real_component                                    |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward_saturation                                             |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward_                                                       |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_backward__leaf_error_preserves_input                            |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu__backward_saturation                                            |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_inplace_saved_version_is_checked                                     |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_cached_numeric_backward_uses_new_gradients                           |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_numeric_backward_cached_launch_uses_forward_stream                   |      1 |      0 |       0 |        1 |
| tests/test_celu_backward.py                               | test_celu_inplace_saved_result_layout                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                       | test_clamp                                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                       | test_clamp_                                                               |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_noncontiguous_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_noncontiguous_input                                   |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_memory_format                                         |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_dtype_mismatched_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_backward_accumulates_into_grad                        |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                              | test_clone_backward_is_an_identity_pass_through                           |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                 | test_concatenate                                                          |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                 | test_concatenate_empty_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                      | test_conv3d                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                      | test_conv3d_padding                                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_rejects_triplet_hyperparameters                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_2d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_2d_dilation                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_1d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_invalid_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_same_strided_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward_noncontiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummax                                                               |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummax_with_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                      | test_cummaxmin_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_large                                           |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                        | test_cumulative_trapezoid_dx                                              |      1 |      0 |       0 |        1 |
| tests/test_diagonal_backward.py                           | test_diagonal_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_coo_all_sparse                                                  |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_coo_hybrid                                                      |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_matches_indices_formula                                         |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_single_entry                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_uncoalesced                                                     |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_nan_inf_values_ignored                                          |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_dense_raises                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_compressed_layouts_raise                                        |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                        | test_dimI_dispatch_stability                                              |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                                      | test_dreglu                                                               |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                            | test_elu_backward_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                            | test_elu_backward_out_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                             | test_embedding_spmdm_matches_embedding_bag                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                             | test_embedding_spmdm_index_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                             | test_embedding_spmdm_noncontiguous_inputs                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                             | test_embedding_spmdm_validation                                           |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv                                                               |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_                                                              |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_low_precision                                                 |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_int_promotion_range                                           |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__range                                                        |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_boundary_values                                               |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                         | test_eye                                                                  |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                         | test_eye_m                                                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_half_to_even                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_empty                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_fake_quantize_per_tensor_affine_invalid_qparams                      |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal_                                              |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__wrap                                         |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view               |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_accuracy_fill_diagonal__non_float                                    |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims              |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                              | test_fill_diagonal__rejects_unequal_higher_dimensions                     |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud                                                      |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_non_float                                            |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_autograd                                             |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_flipud_rejects_zero_dimensional_input                                |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_range                                                |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_identity_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_range_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                 | test_sign_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                             |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_float                                         |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_duplicate                                     |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_int                                           |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_edge                                          |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_negative_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_scalar                                        |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_scalar_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal                                                        |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar_byte                                            |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__byte                                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__byte_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__byte                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__float_range                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_range                                             |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__float_scalar_params                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_scalar_params                                     |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__same_value_extremes                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__float_range                                    |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__int_range                                      |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_scalar_float_wrap                                 |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru_data                                                             |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid_                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid__non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid__special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_same_tensors                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_tensors_same_shape                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_view_of_same_storage                         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_as_strided_views                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_dtypes                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_shapes_different_storages          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_empty_tensors                                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_chunk_views                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_dtype_sweep                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_dispatch_stability                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors                                         |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_weighted                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density                                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_weighted                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_non_uniform_bins                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins_multidim                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins_density_weighted              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_higher_dim_input                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_outliers                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_boundary_edges                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_dims                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out                                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_weighted                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_resize                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_dtype_mismatch                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                      | test_hypot_                                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                            | test_igammac_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__acc_false                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__acc_true                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__unsafe_param                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__error_all_none                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__mixed_none_indices                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__empty_selection_noop                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__negative_index_wraps                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__half_accumulate_duplicates                          |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_gems_route                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_gems_route                                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm                                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_int32_overflow                                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_int32_overflow                                            |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_observes_mat2_inplace_updates                                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_observes_inference_mat2_inplace_updates                       |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_does_not_reuse_packed_mat2_for_distinct_alias                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_k_zero                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_invalid_inputs                                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_mixed_input_devices                                           |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_validation                                                |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                     | test_isclose                                                              |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                        | test_ixor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                        | test_ixor_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                         | test_le_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                         | test_le_scalar_                                                           |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma__value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_well_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma__well_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_large_positive                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma__large_positive                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_negative_poles                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_missing_lgamma_uses_fallback                                         |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_fallback_lgamma                                                      |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma                                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_                                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                     | test_lgamma_byte_                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                | test_linalg_cross                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                | test_linalg_cross_noncontiguous_input_and_out                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                | test_linalg_cross_rejects_different_input_ranks                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                           | test_linalg_ldl_factor                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                             | test_linalg_lu_solve                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                             | test_linalg_lu_solve_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_accuracy_linalg_multi_dot                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_accuracy_linalg_multi_dot_out                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_accuracy_linalg_multi_dot_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                            | test_error_linalg_multi_dot_requires_two_tensors                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander_with_N                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p                                                                |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_                                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p__value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_expanded_grad                                         |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_matches_aten_rounding                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_via_torch_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                         | test_log_sigmoid_forward                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                         | test_log_sigmoid_forward_known_values                                     |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                  | test_logical_or                                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                  | test_logical_or_                                                          |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                          | test_lt                                                                   |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                          | test_lt_scalar                                                            |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter                                              |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_                                             |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_empty_                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_non_contiguous_                              |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                              | test_accuracy_masked_scatter_non_contiguous_empty_                        |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                   | test_matmuladd                                                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_tied_maxima                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_expanded_grad                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_with_indices_backward_entry                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_large_half_scatter                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_public_entry                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_unbatched                               |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                        | test_mish                                                                 |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                        | test_mish_                                                                |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                        | test_mish_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode                                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_repeated_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_byte_boundaries                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_run_boundaries                                                  |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_adjacent_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_many_rows                                                       |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_histogram_launch_boundary                                       |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_byte_histogram_launch_boundary                                  |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_small_rows_launch_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_histogram16_batch_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_large_radix_launch_boundary                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_ascend_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_autograd                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_matches_value_selecting_helper                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_gradient_attribution                                   |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_repeated_values                                        |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_dim0_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                        | test_mode_backward_empty_rows                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                    | test_multiply                                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                    | test_multiply_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                    | test_multiply_low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                    | test_multiply_scalar_low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian                                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_large_flat                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_hygon_flat_above_block_limit                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_large_radix_path                                           |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_all_nan_rows                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim_values_large_int                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim_values_non_contiguous_out                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_out_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_bool_unsupported                                           |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_byte_boundaries                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_out_byte_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim_byte_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                   | test_nanmedian_dim_values_byte_boundaries                                 |      1 |      0 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                  | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                  | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                  | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                  | test_nondefault_stream                                                    |      1 |      0 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                  | test_empty_normalized_dimension                                           |      1 |      0 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                  | test_strided_layer_norm_gradients                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                | test_nested_view_from_buffer_copy                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                | test_nested_view_from_buffer_copy_oversized_tail                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_dtypes                                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cases                                                 |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_argument_errors                                       |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_rejects_bool_arguments                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_paths                                          |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_sparse_group_fallback                          |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_bfloat16_special_values                        |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum                                                        |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum_output_is_normalized                                   |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like                                                            |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_constant                                                   |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_reflect                                                    |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_replicate                                                  |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_circular                                                   |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory                                                           |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory_registered_on_composite_key                               |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory_preserves_already_pinned_storage                          |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_zero_gradient_ownership                                              |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_zero_gradient_is_dense_writable_and_fresh                            |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_input_value_mutation_does_not_invalidate_zero_derivative             |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_inference_has_no_backward_plan_or_saved_input                        |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_zero_backward_active_backend_stream                                  |      1 |      0 |       0 |        1 |
| tests/test_prelu.py                                       | test_prelu                                                                |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_default_range                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_integer_default_range                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_bool_default_range                                            |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_bounded                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_integer_bounded                                               |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_to_only                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_covers_every_value_of_small_interval                          |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_matches_reference_moments                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_endpoints_are_rounded                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_int32_full_int32_interval                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_int64_wide_interval                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_int64_full_int64_interval                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_rejects_inverted_interval                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_rejects_out_of_bounds_interval                                |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_empty_tensor_is_a_no_op                                       |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_non_contiguous_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_tail_shapes                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_consecutive_calls_advance_generator                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_wide_interval_consecutive_calls_advance_generator             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_uses_the_supplied_generator                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_from_                                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_from_without_to                                               |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_to_                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_to_integer                                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                   | test_reflection_pad1d_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_relu6_.py                                      | test_relu6_                                                               |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward_rejects_mismatched_leading_shape          |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_pitched_rows                                                |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_compact_fallback                                            |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_core_dim_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_core_dim_capped                                      |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_small_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_review_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_review_weight_gradient                               |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90                                                                |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_spec_grid                                                      |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_dims_high_rank                                                 |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_dims_general                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                 | test_rrelu_with_noise_functional                                          |      1 |      0 |       0 |        1 |
| tests/test_scalar_tensor.py                               | test_scalar_tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_prod_launch_boundary                                  |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_                                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_high_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce__high_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_high_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_high_dim_active_prefix                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce__high_dim_active_prefix                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_high_dim_active_prefix                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_5d_canonical_gate                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce__empty                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_high_contention                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_prod_nan                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_invalid_reduce                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_invalid_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_dtype_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_prod_partial_blocks                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_inplace_prod_partial_blocks                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_prod_partial_blocks                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_two_                                                  |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                        | test_set_source_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                        | test_set_source_tensor_storage_offset                                     |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                        | test_set_default                                                          |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                         | test_sin                                                                  |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                         | test_sin_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d                                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_projection                                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_out                                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_wide_tile_selection                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_unbatched                                        |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_negative_padding                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_non_square_geometry                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_strided_input                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_channels_last                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_symint_pair                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                         | test_slow_conv_dilated2d_error_message                                    |      1 |      0 |       0 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_kl3                                     |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_dispatch_kl3                            |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_strided_kl3                             |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_short_mask_kl3                          |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_device_mismatch_kl3                     |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                  | test_and_tensor_non_contiguous                                            |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                               | test_w4a8_g128_matches_reference                                          |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                               | test_w4a8_g128_decode_is_repeatable                                       |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                            | test_bf16_stable_rows                                                     |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                            | test_torch_sort_stable_dispatches_bf16_rows                               |      0 |      0 |       1 |        1 |
| tests/test_bitwise_and_tensor.py                          | test_bitwise_and_tensor_                                                  |      0 |      0 |       1 |        1 |
| tests/test_cast_Short.py                                  | test_cast_Short_strided                                                   |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_accuracy_conv_transpose2d_supported                                  |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_accuracy_conv_transpose2d_extended_parameters                        |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_invalid_groups_raise                                |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_invalid_arguments_raise                             |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_unsupported_dtype_raise                             |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_unbatched_3d_matches_pytorch                        |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                 |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm                                              |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm_with_alpha                                   |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm_transpose                                    |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__fp8                                                          |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_fp8_range                                                     |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__fp8_range                                                    |      0 |      0 |       1 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_complex                                              |      0 |      0 |       1 |        1 |
| tests/test_flipud.py                                      | test_accuracy_flipud_noncontiguous                                        |      0 |      0 |       1 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                   |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_bin_edge_precision                      |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_zero_total                      |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_signed_weights                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross.py                                | test_linalg_cross_conjugated_view                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander_complex                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                               | test_linalg_vander_with_N_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                       | test_log1p_float8                                                         |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                       | test_log1p_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                              | test_evas_masked_scatter_capture_bounds                                   |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                   | test_matmuladd_strided_other                                              |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                   | test_matmuladd_strided_input                                              |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_channels_last_3d                        |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_float64                                 |      0 |      0 |       1 |        1 |
| tests/test_mode.py                                        | test_mode_backward_large_tile_grid                                        |      0 |      0 |       1 |        1 |
| tests/test_multiply.py                                    | test_multiply_low_precision_fp8                                           |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cuda_complex                                          |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cuda_paths                                            |      0 |      0 |       1 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory_musa_input_ids                                            |      0 |      0 |       1 |        1 |
| tests/test_poisson_backward.py                            | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_random_.py                                     | test_random_float64_default_range                                         |      0 |      0 |       1 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_empty_rows                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_tensor_wise                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_out_dtype_default                               |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_use_fast_accum                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_rejects_bias                                    |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_matches_native                                  |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_inplace_extrema_special_values                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_sum_contention                                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_amin_nan_layout                                       |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                         | test_accuracy_max_pool3d_backward_unselected_inputs                       |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                           |    512 |      1 |      59 |      572 |
|                 filepath                  |                          function                          | passed | skipped | SUBTOTAL |
| ----------------------------------------- | ---------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_soft_margin_loss_backward.py   | test_soft_margin_loss_backward                             |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py    | test_sparse_bsc_tensor_unsafe                              |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py    | test_sparse_bsc_tensor_unsafe_dtype                        |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py    | test_sparse_bsc_tensor_unsafe_skips_index_validation       |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py    | test_sparse_csr_tensor_unsafe                              |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py    | test_sparse_csr_tensor_unsafe_hybrid                       |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py    | test_sparse_csr_tensor_unsafe_skips_index_validation       |      1 |       0 |        1 |
| tests/test_special_airy_ai_backward.py    | test_special_airy_ai_nondifferentiable                     |      1 |       0 |        1 |
| tests/test_special_erfinv.py              | test_special_erfinv                                        |      1 |       0 |        1 |
| tests/test_special_erfinv.py              | test_special_erfinv_out                                    |      1 |       0 |        1 |
| tests/test_special_erfinv.py              | test_special_erfinv_                                       |      1 |       0 |        1 |
| tests/test_special_i1e.py                 | test_special_i1e                                           |      1 |       0 |        1 |
| tests/test_special_i1e.py                 | test_special_i1e_out                                       |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py  | test_special_modified_bessel_i0                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py  | test_special_modified_bessel_i0_out                        |      1 |       0 |        1 |
| tests/test_special_softmax.py             | test_special_softmax                                       |      1 |       0 |        1 |
| tests/test_special_softmax.py             | test_special_softmax_with_dtype                            |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py        | test_config_round_trip                                     |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py        | test_benchmark_round_trip                                  |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py        | test_reload_existing_db_via_automap                        |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py        | test_blob_mode_round_trip                                  |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py         | test_standard_gamma_grad                                   |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py         | test_standard_gamma_grad_near_mode                         |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py         | test_standard_gamma_grad_away_from_mode                    |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py         | test_standard_gamma_grad_small_output                      |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py         | test_standard_gamma_grad_mismatched_dtype_raises           |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py         | test_standard_gamma_grad_integer_dtype_raises              |      1 |       0 |        1 |
| tests/test_sum_to_size.py                 | test_sum_to_size                                           |      1 |       0 |        1 |
| tests/test_sum_to_size.py                 | test_sum_to_size_extreme                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim                                        |      1 |       0 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim_dtypes                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim_none                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim_noncontiguous                          |      1 |       0 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim_out                                    |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d                                           |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_kernel_padding_stride                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_without_bias                              |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_default_bias                              |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_int_kernel_and_defaults                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_empty                                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_noncontiguous_input                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_does_not_mutate_operands                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_rejects_unsupported_dtype                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_rejects_non_tensor_weight                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_rejects_rank3_weight                      |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                 | test_thnn_conv2d_rejects_cin_mismatch                      |      1 |       0 |        1 |
| tests/test_topk.py                        | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic |      1 |       0 |        1 |
| tests/test_topk.py                        | test_topk_ascend_dsa                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                   | test_trilinear_basic                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                   | test_trilinear_with_reduction                              |      1 |       0 |        1 |
| tests/test_trilinear.py                   | test_trilinear_broadcast                                   |      1 |       0 |        1 |
| tests/test_trilinear.py                   | test_trilinear_large_reduction                             |      1 |       0 |        1 |
| tests/test_trilinear.py                   | test_trilinear_out                                         |      1 |       0 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_regressions                        |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_value_ranges                              |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_negative_dim                              |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_non_contiguous                            |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_zero_numel_dim                            |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_one_dim_to_zero_dim                       |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_zero_dim_raises                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_out_of_range_dim_raises                   |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_result_independence                       |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_dim_meaningful_shape                      |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy                                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_low_precision                             |      1 |       0 |        1 |
| tests/test_unbind_copy.py                 | test_unbind_copy_default_dim                               |      1 |       0 |        1 |
| tests/test_unique.py                      | test_unique2                                               |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py      | test_upsample_bilinear2d_aa                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py      | test_upsample_bilinear2d_aa_downsampling                   |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py      | test_upsample_bilinear2d_aa_non_contiguous                 |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py      | test_upsample_bilinear2d_aa_empty_and_singleton            |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py | test_upsample_nearest3d_backward                           |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py | test_upsample_nearest3d_backward_with_scales               |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py | test_upsample_nearest3d_backward_grad_input                |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander                                                |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_int                                            |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_int64_large                                    |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_negative_values                                |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_zero_n                                         |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_negative_n                                     |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_invalid_rank                                   |      1 |       0 |        1 |
| tests/test_vander.py                      | test_vander_output_dtype                                   |      1 |       0 |        1 |
| tests/test_view_copy.py                   | test_view_copy                                             |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_end_to_end                              |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_direct                                  |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_expanded_grad                           |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_empty                                   |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_noncontiguous                           |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_forward_only_override                   |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_rejected_call_preserves_data            |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_version_increments_exactly_once         |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_grid_capped_at_program_limit            |      1 |       0 |        1 |
| tests/test_zero_backward.py               | test_zero_backward_keeps_cpu_autograd                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py    | test_sparse_csr_tensor_unsafe_dtype                        |      0 |       1 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim_large                                  |      0 |       1 |        1 |
| tests/test_take_along_dim.py              | test_take_along_dim_large_transposed                       |      0 |       1 |        1 |
| tests/test_topk.py                        | test_topk                                                  |      0 |       1 |        1 |
| tests/test_topk.py                        | test_topk_3d_lastdim                                       |      0 |       1 |        1 |
| tests/test_topk.py                        | test_topk_non_contiguous_input                             |      0 |       1 |        1 |
| tests/test_topk.py                        | test_topk_radix_tle_large_fp32_k256_correctness            |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_basic                              |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_reduction                          |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_expand_broadcast                   |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_expand_rounding                    |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_noncontiguous_and_selective        |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_registered_dispatch                |      0 |       1 |        1 |
| tests/test_trilinear.py                   | test_trilinear_backward_fused_kernel_count                 |      0 |       1 |        1 |
| tests/test_vander.py                      | test_vander_fp64                                           |      0 |       1 |        1 |
| tests/test_vander.py                      | test_vander_complex                                        |      0 |       1 |        1 |
| TOTAL                                     |                                                            |     94 |      16 |      110 |
