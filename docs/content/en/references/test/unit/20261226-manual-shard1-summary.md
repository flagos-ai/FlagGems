|                         filepath                         |                                function                                | passed | skipped | SUBTOTAL |
| -------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/core/test_benchmark_preflight.py                   | test_preflight_runs_candidate_once_per_selected_case                   |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_preflight_without_override_preserves_gems_dispatch                |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_preflight_failure_cannot_be_recorded_as_passed                    |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_preflight_rejects_legacy_and_empty_case_plans                     |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_preflight_report_replaces_stale_data                              |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_unknown_or_unexecuted_case_and_all_skip_cannot_pass               |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_preflight_rejects_conflicting_cli_modes                           |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_profile_still_uses_shared_candidate_resolution                    |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_pytest_profile_plugin_dispatch                                    |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_benchmark_times_reference_and_live_override_separately            |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_profile_invokes_kernel_returns_false_for_cpu_only                 |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_profile_invokes_kernel_returns_true_for_device_event              |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_base_without_device_kernel_is_rejected                            |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_base_with_device_kernel_is_accepted                               |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_verify_base_invokes_kernel_caches_result                          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_verify_base_invokes_kernel_caches_failure                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_benchmark_cannot_claim_an_unused_override                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_case_invokes_kernel_passes                           |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_case_no_kernel_records_false                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_all_cases_run_by_default                             |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_failure_records_error                                |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_legacy_fallback_invokes_kernel                       |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_legacy_fallback_no_kernel                            |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_rejects_empty_case_plan                              |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_session_passes_if_all_operators_have_kernel          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_session_fails_if_any_operator_has_no_kernel          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_session_fails_if_no_kernel                           |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_session_fails_if_no_records                          |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_does_not_downgrade_interrupt                         |      1 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                   | test_kernel_check_rejects_conflicting_cli_modes                        |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_benchmark_runs_original_baseline_once                             |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_backward_reference_uses_original_grad_semantics                   |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_skip_native_is_not_a_pass_or_failure                              |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_reference_failure_is_not_passed                                   |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_capability_failures_are_recorded_individually_and_later_cases_run |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_failure_categories_do_not_guess_api_or_dtype_support              |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_capability_failure_does_not_continue_after_sync_failure           |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_reference_interrupt_propagates_and_leaves_unexecuted_cases        |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_capability_failure_before_invocation_keeps_zero_call_count        |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_source_skip_preserves_node_semantics_and_unexecuted_records       |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_unsupported_custom_runner_cannot_execute_candidate                |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_conflicting_modes_are_rejected                                    |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_reference_report_replaces_stale_data_and_preserves_case_skips     |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_reference_unknown_case_selection_fails                            |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_partial_calls_before_pytest_skip_do_not_claim_complete_readiness  |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_reference_mode_cannot_run_correctness_pytest                      |      1 |       0 |        1 |
| tests/core/test_reference_only.py                        | test_reference_only_defaults_to_core_without_changing_normal_defaults  |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                      | ModelSourceTests.test_defaults_and_once_only                           |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                      | ModelSourceTests.test_explicit_sources_including_empty_are_preserved   |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                      | ModelSourceTests.test_manifest_schema_and_wheel_data                   |      1 |       0 |        1 |
| tests/flagtune/test_model_source.py                      | ModelSourceTests.test_version_preferences_preserved                    |      1 |       0 |        1 |
| tests/test_Concat.py                                     | test_Concat                                                            |      1 |       0 |        1 |
| tests/test__linalg_slogdet.py                            | test__linalg_slogdet                                                   |      1 |       0 |        1 |
| tests/test__resize_output_.py                            | test_resize_output_                                                    |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense                               |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_special_values                |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_mask_layout                   |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_offset_views                  |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_unsupported_dtype             |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_invalid_input_rank            |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_invalid_input_layout          |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test__sparse_semi_structured_apply_dense_invalid_mask                  |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test_sparse_semi_structured_apply_dense_dispatch                       |      1 |       0 |        1 |
| tests/test_abs.py                                        | test_abs                                                               |      1 |       0 |        1 |
| tests/test_abs.py                                        | test_abs_                                                              |      1 |       0 |        1 |
| tests/test_abs.py                                        | test_abs_backward                                                      |      1 |       0 |        1 |
| tests/test_abs.py                                        | test_abs_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_abs.py                                        | test_abs_backward_special_values                                       |      1 |       0 |        1 |
| tests/test_abs.py                                        | test_abs_backward_fused_kernel_count                                   |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                        | test_accuracy_adaptive_avg_pool2d_forward                              |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                        | test_accuracy_adaptive_avg_pool2d_boundary_layout                      |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                        | test_accuracy_adaptive_avg_pool2d_out                                  |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                        | test_accuracy_adaptive_avg_pool2d_out_layout                           |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                        | test_accuracy_adaptive_avg_pool2d_out_resizes                          |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add                                                               |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_alpha_one                                                     |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_complex                                                       |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_                                                              |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_tensor_scalar                                                 |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_tensor_scalar_                                                |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_scalar_tensor                                                 |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_scalar_scalar                                                 |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward                                                      |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_alpha_one_backward                                            |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_broadcast                                            |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_complex                                              |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_single_input                                         |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_mixed_dtype                                          |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_empty                                                |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_backward_fused_kernel_count                                   |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_contract_rejects_integer_alpha_before_writes                  |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_contract_uses_result_dtype_for_alpha                          |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_contract_allows_only_cpu_scalars_across_devices               |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_integral_alpha_range_before_writes                            |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_integral_alpha_range_boundary                                 |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_integral_alpha_uses_promoted_dtype_for_inplace                |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_integral_alpha_scalar_abi_before_dispatch                     |      1 |       0 |        1 |
| tests/test_add.py                                        | test_add_inplace_cpu_scalar_destination_stays_on_cpu                   |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul                                                           |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_out_broadcast                                             |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward                                                  |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_registered_dispatch                              |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_broadcast                                        |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_single_input                                     |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_mixed_dtype_scalar_promotion                     |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_fast_plan_scalar_type                            |      1 |       0 |        1 |
| tests/test_addcmul.py                                    | test_addcmul_backward_fused_kernel_count                               |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_real_dtypes                                               |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_complex_dtypes                                            |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_0d                                                        |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_1d_matches_native_error                                   |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_mutation_through_view                                     |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_conjugate_bit_input                                       |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_dispatch_stability                                        |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_matches_native_view_table                                 |      1 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_diagnostics_parity                                        |      1 |       0 |        1 |
| tests/test_alpha_dropout_.py                             | test_alpha_dropout_                                                    |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle                                                             |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_complex                                            |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_real                                               |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_zero_and_axes                                      |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_registered_dispatch                                |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_noncontiguous                                      |      1 |       0 |        1 |
| tests/test_angle.py                                      | test_angle_backward_single_kernel                                      |      1 |       0 |        1 |
| tests/test_archsinh.py                                   | test_arcsinh_                                                          |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_many_short_rows                                           |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_many_tiny_rows_extrema                                    |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_accuracy_argsort                                                  |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_byte_boundaries                                           |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_stable_extrema                                            |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_nan_payload_matches_torch                                 |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_scalar_empty                                              |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_invalid_dim                                               |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_strided_3d                                                |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_large_tiled_launch_boundary                               |      1 |       0 |        1 |
| tests/test_argsort.py                                    | test_argsort_merge_buffer_parity                                       |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin                                                              |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_                                                             |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_range                                                        |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_integer                                                      |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_boundary_values                                              |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_all_integer                                                  |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_special_values                                               |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_noncontiguous                                                |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_zero_size                                                    |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__range                                                       |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__inplace_identity                                            |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__noncontiguous                                               |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin__zero_size                                                   |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward                                                     |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_special_values                                      |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_strided_and_expanded                                |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_matches_aten_rounding                               |      1 |       0 |        1 |
| tests/test_asin.py                                       | test_asin_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_atan_backward.py                              | test_atan_backward                                                     |      1 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_real_dispatch                                            |      1 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_uses_gems_compute                                        |      1 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_cached_launch_stream_and_fresh_values                    |      1 |       0 |        1 |
| tests/test_atan_backward.py                              | test_backward_keeps_first_order_contract                               |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                                 | test_avg_pool1d                                                        |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                                 | test_avg_pool1d_default_stride                                         |      1 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_native_batch_norm                                                 |      1 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_batch_norm                                                        |      1 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_batch_norm_backward                                               |      1 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_native_batch_norm_no_running_stats                                |      1 |       0 |        1 |
| tests/test_batch_norm.py                                 | test_native_batch_norm_mismatched_running_stats                        |      1 |       0 |        1 |
| tests/test_batch_norm_no_update.py                       | test_batch_norm_no_update                                              |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_backward_real_dispatch                                            |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_backward_uses_gems_compute                                        |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_real_dispatch                                    |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_                                               |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward__leaf_error_preserves_input                    |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_tensor_probability                             |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_backward_strided_storage                                |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_results_are_independent                             |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_accumulates_into_existing_leaf_grad                 |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_cached_launch_uses_forward_stream                   |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_                                        |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_independent_outputs                     |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_backward_cached_stream                           |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_bernoulli_tensor_forward_probability_statistics                   |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_zero_backward_active_backend_stream                               |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_tensor_zero_backward_active_backend_stream                        |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_tensor_probability_double                                         |      1 |       0 |        1 |
| tests/test_bernoulli_backward_.py                        | test_registered_bernoulli__gradient                                    |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount                                                 |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_with_weights                                    |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_with_minlength                                  |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_empty                                           |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_single                                          |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_all_zeros                                       |      1 |       0 |        1 |
| tests/test_bincount.py                                   | test_accuracy_bincount_weights_edge_cases                              |      1 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                          | test_bitwise_or_scalar                                                 |      1 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                          | test_bitwise_or_scalar_                                                |      1 |       0 |        1 |
| tests/test_blackman_window.py                            | test_blackman_window                                                   |      1 |       0 |        1 |
| tests/test_blackman_window.py                            | test_blackman_window_periodic                                          |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod                                                    |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_int_bool                                           |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_sequence_form                                      |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_row_order                                          |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_backward                                           |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_nan_inf                                            |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_empty_list                                 |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_multidim_input                             |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_mixed_device                               |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_mixed_dtype                                |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_rejects_non_tensor                                 |      1 |       0 |        1 |
| tests/test_cartesian_prod.py                             | test_cartesian_prod_backward_mixed_requires_grad                       |      1 |       0 |        1 |
| tests/test_cast_Short.py                                 | test_cast_Short                                                        |      1 |       0 |        1 |
| tests/test_cast_Short.py                                 | test_cast_Short_strided                                                |      1 |       0 |        1 |
| tests/test_cast_Short.py                                 | test_cast_Short_complex_real_component                                 |      1 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward                                                    |      1 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_zero_distance                                      |      1 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_padded_lanes_no_nan                                |      1 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_p_zero                                             |      1 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_partial_zero_diff                                  |      1 |       0 |        1 |
| tests/test_channel_shuffle.py                            | test_channel_shuffle                                                   |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward                                                    |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_expanded_grad                                      |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_strided_grad                                       |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_unused_chunk                                       |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_empty_dim                                          |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_more_chunks_than_elems                             |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_backward_accumulates                                        |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_forward_is_a_view                                           |      1 |       0 |        1 |
| tests/test_chunk_backward.py                             | test_chunk_through_dispatch                                            |      1 |       0 |        1 |
| tests/test_clamp_nan.py                                  | test_clamp_scalar_nonfinite_contract                                   |      1 |       0 |        1 |
| tests/test_clamp_nan.py                                  | test_clamp_tensor_bound_nonfinite_contract                             |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_csr                                          |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_bsr                                          |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_mutation_through_view                        |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_unsupported_layouts                          |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_dispatch_stability                           |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_dispatch_sentinel                            |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_int32_indices                                |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_batched                                      |      1 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_empty_csr                                    |      1 |       0 |        1 |
| tests/test_concatenate.py                                | test_concatenate                                                       |      1 |       0 |        1 |
| tests/test_concatenate.py                                | test_concatenate_empty_tensor                                          |      1 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d                                                            |      1 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d_padding                                                    |      1 |       0 |        1 |
| tests/test_conv1d.py                                     | test_conv1d_dilation                                                   |      1 |       0 |        1 |
| tests/test_conv_tbc_backward.py                          | test_conv_tbc_backward                                                 |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward                                              |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_layout                                       |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_empty_batch                                  |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_empty_channel                                |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_invalid                                      |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_deterministic                                |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_out                                          |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_large_reduction                              |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_fp64_precision                               |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_64bit_address                                |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_out_strided                                  |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_out_input_alias                              |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_invalid_tensors                              |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_spatial_boundaries                           |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_repeated_input_alias                         |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_channel_tiles                                |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_large_dilation                               |      1 |       0 |        1 |
| tests/test_convolution_backward.py                       | test_convolution_backward_fresh_buffers                                |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh                                                              |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_                                                             |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_out                                                          |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_special_values                                               |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_empty                                                        |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_even_property                                                |      1 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_noncontiguous                                                |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices                                                      |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_bsr                                                  |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_batched                                              |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_int32_buffer                                         |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_alias_and_mutation                                   |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_dispatch_stability                                   |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_dispatch_sentinel                                    |      1 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_unsupported_layout_raises                            |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm                                                  |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_layout                                           |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fp64_inference_variance                          |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out                                              |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_constant_running_var                             |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_adversarial                                      |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_invalid                                          |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_autograd_after_registration                      |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_singleton                                        |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_empty                                            |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_parameter_shape                                  |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fused_boundary                                   |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_invalid                                      |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_registered                                   |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_singleton_stride                                 |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_inference_placeholders                       |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fast_path_boundaries                             |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_fast_path                                    |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_forward                                            |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_backward                                           |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_varying_lengths                                    |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_padded_steps                                       |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_empty_target                                       |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_autograd                                           |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_weighted_grad                                      |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_tensor_lengths                                     |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_validation_on_both_paths                           |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_invalid_target_layout                              |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_invalid_blank                                      |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_dispatch_overloads                                 |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_out_reuses_registered_default                      |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_native_autograd_scales_by_batch                    |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_zero_infinity                                      |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_infeasible_alignment                               |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_empty_input                                        |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_empty_axis_rejected                                |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_invalid_targets                                    |      1 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_deterministic                                      |      1 |       0 |        1 |
| tests/test_cummin_helper.py                              | test_cummin_helper                                                     |      1 |       0 |        1 |
| tests/test_cummin_helper.py                              | test_cummin_helper_with_nan                                            |      1 |       0 |        1 |
| tests/test_cummin_helper.py                              | test_cummin_helper_dim                                                 |      1 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_strided                                                 |      1 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_sparse_coo                                              |      1 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_sparse_compressed                                       |      1 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_matches_reference_table                                 |      1 |       0 |        1 |
| tests/test_dense_dim.py                                  | test_dense_dim_disjoint_from_native_neighbors                          |      1 |       0 |        1 |
| tests/test_diag_embed_backward.py                        | test_diag_embed_backward                                               |      1 |       0 |        1 |
| tests/test_diag_embed_backward.py                        | test_diag_embed_backward_bridge                                        |      1 |       0 |        1 |
| tests/test_diag_embed_backward.py                        | test_diag_embed_backward_use_gems_entry                                |      1 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward                                                  |      1 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_functional                                       |      1 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_negative_input                                   |      1 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_igamma_precision                                 |      1 |       0 |        1 |
| tests/test_digamma_backward.py                           | test_digamma_backward_use_gems_entry                                   |      1 |       0 |        1 |
| tests/test_div.py                                        | test_true_divide_inplace_strided_storage                               |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_tensor                                                 |      1 |       0 |        1 |
| tests/test_div.py                                        | test_true_divide_preserves_subnormals                                  |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_tensor_                                                |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_float                                             |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_int                                               |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_float_                                            |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_mode_int_                                              |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_float                                             |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_int                                               |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_float_                                            |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_mode_int_                                              |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_scalar                                                 |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_scalar_                                                |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_                                                       |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_tensor                                                 |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_scalar                                                 |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_complex_complex                                               |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_complex_float_tensor                                          |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_int                                                    |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_complex_int_scalar                                            |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_out_tensor_tensor                                             |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_out_tensor_scalar                                             |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_out_scalar_tensor                                             |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_tensor                                                   |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_scalar                                                   |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_tensor_                                                  |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_mode_scalar_                                                  |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_tensor_low_precision                                          |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_low_precision                                          |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_value_ranges                                           |      1 |       0 |        1 |
| tests/test_div.py                                        | test_div_scalar_low_precision_value_ranges                             |      1 |       0 |        1 |
| tests/test_div.py                                        | test_trunc_division_mixed_tensor_schema                                |      1 |       0 |        1 |
| tests/test_div.py                                        | test_fp64_python_scalar_survives_runtime_abi                           |      1 |       0 |        1 |
| tests/test_div.py                                        | test_inplace_pointwise_rejects_floating_result_for_integer_destination |      1 |       0 |        1 |
| tests/test_div.py                                        | test_mixed_scalar_default_float64_keeps_allocation_dtype               |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack                                                            |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_int_bool                                                   |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_zero_sized                                                 |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_element_order                                              |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_nan_inf                                                    |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_mixed_dtype_promotion                                      |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_mixed_real_complex                                         |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_rejects_mismatched_shapes                                  |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_rejects_empty_list                                         |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_rejects_non_tensor                                         |      1 |       0 |        1 |
| tests/test_dstack.py                                     | test_dstack_backward                                                   |      1 |       0 |        1 |
| tests/test_elu_backward_out.py                           | test_elu_backward_out                                                  |      1 |       0 |        1 |
| tests/test_elu_backward_out.py                           | test_elu_backward_out_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward                                         |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_use_gems_entry                          |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_general_p_and_duplicates                |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_renorm_bridge                           |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_fused_threshold_and_noncontiguous       |      1 |       0 |        1 |
| tests/test_embedding_renorm_backward.py                  | test_embedding_renorm_backward_autograd_bridge_threshold               |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq                                                                |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar                                                         |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_integer_precision                                              |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_integer_precision                                       |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_float_scalar                                            |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_range                                                          |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_broadcast                                                      |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_special_values                                                 |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_range                                                   |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_wrapped_number                                          |      1 |       0 |        1 |
| tests/test_eq.py                                         | test_eq_scalar_special_values                                          |      1 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward                                           |      1 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_broadcast                                 |      1 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_empty                                     |      1 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_non_contiguous                            |      1 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_zero_distance                             |      1 |       0 |        1 |
| tests/test_euclidean_dist_backward.py                    | test_euclidean_dist_backward_batched                                   |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine                        |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_grad_factor            |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine                          |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams           |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_half_to_even             |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous            |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_accuracy_fake_quantize_per_tensor_affine_empty                    |      1 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py            | test_fake_quantize_per_tensor_affine_invalid_qparams                   |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_dtype_sweep                                      |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward                                                  |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_matches_irfft_autograd                           |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_tensor_dim                                       |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_odd_n                                            |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_empty                                            |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_rejects_complex_input                            |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_rejects_bad_norm                                 |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_rejects_bad_dim                                  |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_large_n_int64                                    |      1 |       0 |        1 |
| tests/test_fft_c2r_backward.py                           | test_fft_c2r_backward_quick                                            |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix_                                                              |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__byte                                                         |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__range                                                        |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__integer_identity                                             |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__special_values                                               |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__infinite_values                                              |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__noncontiguous                                                |      1 |       0 |        1 |
| tests/test_fix_.py                                       | test_fix__empty_and_zero_dim                                           |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor                                         |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_noncontiguous_and_special_values        |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out                                     |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_out                                     |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_out                                     |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out_noncontiguous                       |      1 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_out_rejects_non_double_output                         |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor                                                       |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_byte                                                  |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar                                                       |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_inplace                                               |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_inplace                                               |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_byte                                                  |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_inplace_byte                                          |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_value_ranges                                          |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_params                                                |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_broadcast                                             |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_preserves_wide_values                                        |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_range                                                 |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_int_range                                             |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_broadcast                                             |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_noncontig                                             |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_int_broadcast                                         |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_int_zero_size                                         |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_special_values                                        |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_bool_rejects                                          |      1 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_reference_rounding_before_widening                    |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_operator_markers_are_declared                                     |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_ops                                              |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_ops_registration_key_exists                               |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_ops_registration_is_live                                  |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_paired_noncontiguous                             |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_broadcast_zero_dim_operand                                |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_broadcast_preserves_scalar_promotion                      |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_broadcast_rejects_expanding_destination                   |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_ops_length_mismatch_rejected                              |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_reduction_orders                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_zero_writes_through_views                        |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_ops_launch_count_is_independent_of_list_length            |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_int_promotion                                    |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_inplace_rejects_promotion                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_ops_dtype_sets_match_aten                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_bool                                             |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_bool_storage                                     |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_add_alpha                                        |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_alpha_keeps_one_launch                                    |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_copy_mixed_dtype                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_max_large_values                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_norm_orders                                      |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_norm_all_zero                                    |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_accuracy_foreach_pow_bool_base                                    |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_signed_zero_raw_witness                               |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_underflow_signed_zero                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_bounded_launch_contract                               |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_binary_packed_signed_lanes                                |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_slow_special_values                                   |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_tensor_fractional_special_values                      |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_reverse_pow_slow_special_values                           |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_negative_magnitude_special                            |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_fp64_special_uses_unrounded_operands                  |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_pow_list_rejects_bool                                     |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_clamp_scalar_rejects_bool                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_add_fp16_common_scalar_matches_scalar_list                |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_typed_groups                                         |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_conversion                                           |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_broadcast_and_independent_strides                    |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_prevalidates_late_shape_error                        |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_forwards_non_blocking_transfer                       |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_graph_replay_keeps_no_temporary_metadata             |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_public_entry_log                                     |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_alias_order                                          |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_partial_alias_rejected_before_writes                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_updates_version_once                                 |      1 |       0 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_capped_grid_covers_multiple_tiles                    |      1 |       0 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_accuracy_fractional_max_pool3d                                    |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__basic                                              |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__options                                            |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__grad_scale                                         |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__found_inf                                          |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__empty                                              |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__mixed_empty_and_nonempty                           |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__mismatched_list_lengths                            |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__mismatched_tensor_properties                       |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__later_entry_bad_dtype_or_device                    |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__later_entry_bad_state_step                         |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__multi_tensor                                       |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__transposed_parity                                  |      1 |       0 |        1 |
| tests/test_fused_adagrad_.py                             | test_fused_adagrad__internal_overlap_rejected                          |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py             | test_fused_moving_avg_obs_fq_helper                                    |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py             | test_fused_moving_avg_obs_fq_helper_rejects_non_fp32                   |      1 |       0 |        1 |
| tests/test_gcd_.py                                       | test_gcd_                                                              |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_values                                                        |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_tile_config                                                   |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_element_order                                                 |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_strided_input                                                 |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_mixed_dtype                                                   |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_backward                                                      |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_special_values                                                |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_invalid_rank                                                  |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_unsupported_dtype                                             |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_out                                                           |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_invalid_out                                                   |      1 |       0 |        1 |
| tests/test_ger.py                                        | test_ger_non_tensor_operand                                            |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleNearest4D.test_nearest_zeros_4d_small                    |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleNearest4D.test_nearest_zeros_4d_medium                   |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleNearest4D.test_nearest_all_padding_modes                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleNearest4D.test_nearest_upsample                          |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleNearest4D.test_nearest_downsample                        |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleEdgeCases.test_grid_out_of_bounds_zeros                  |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleEdgeCases.test_grid_out_of_bounds_border                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleEdgeCases.test_nan_in_grid                               |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleEdgeCases.test_align_corners_difference                  |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleEdgeCases.test_identity_grid                             |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleValidation.test_invalid_input_dimensions                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleValidation.test_invalid_mode                             |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleValidation.test_invalid_padding_mode                     |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleValidation.test_bicubic_5d_not_supported                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small                  |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small_align_corners    |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBilinear4D.test_bilinear_all_padding_modes               |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBilinear4D.test_bilinear_upsample                        |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBilinear4D.test_bilinear_downsample                      |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBicubic4D.test_bicubic_zeros_4d_small                    |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleBicubic4D.test_bicubic_all_padding_modes                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSample5D.test_5d_nearest_zeros_small                           |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSample5D.test_5d_all_modes_padding                             |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSample5D.test_5d_bicubic_not_supported                         |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_1x1_minimum_size                       |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_2x2_small_size                         |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_4x4_small_size                         |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_256x256_large_size                     |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_512x512_very_large_size                |      1 |       0 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_1024x1024_very_large_size              |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor_                                                        |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__byte                                                   |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__float_range                                            |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__int_range                                              |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__broadcast                                              |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__small_shapes_float                                     |      1 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__same_value_extremes                                    |      1 |       0 |        1 |
| tests/test_hardswish_backward.py                         | test_hardswish_backward                                                |      1 |       0 |        1 |
| tests/test_heaviside_.py                                 | test_heaviside_                                                        |      1 |       0 |        1 |
| tests/test_hspmm.py                                      | test_hspmm_accuracy                                                    |      1 |       0 |        1 |
| tests/test_hspmm.py                                      | test_hspmm_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_hspmm.py                                      | test_hspmm_uncoalesced_input                                           |      1 |       0 |        1 |
| tests/test_hypot_backward.py                             | test_hypot_backward                                                    |      1 |       0 |        1 |
| tests/test_hypot_backward.py                             | test_hypot_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_hypot_backward.py                             | test_hypot_backward_mixed_dtype                                        |      1 |       0 |        1 |
| tests/test_hypot_backward.py                             | test_hypot_backward_grad_fn                                            |      1 |       0 |        1 |
| tests/test_hypot_backward.py                             | test_hypot_backward_bfloat16_scalar_reduction                          |      1 |       0 |        1 |
| tests/test_hypot_backward.py                             | test_hypot_backward_single_input_grad                                  |      1 |       0 |        1 |
| tests/test_igammac_backward.py                           | test_igammac_backward                                                  |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_scalar                                                 |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_scalar_                                                |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_tensor_value                                           |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_duplicate_index                                        |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_large_row_fill                                         |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_grid_stride                                            |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_noncontiguous_int32_inplace                            |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_int64_tail_inplace                                     |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_int64_tail_out_of_place                                |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_int64_tail_strided                                     |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_int64_tail_launch_partition                            |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_int64_copy_tail_launch_partition                       |      1 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_backward                                               |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy                                                      |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_empty                                                |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_out                                                  |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy                                                     |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_empty                                               |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out                                                 |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out_noncontiguous_out                               |      1 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_noncoo_layout_raises_not_implemented                |      1 |       0 |        1 |
| tests/test_ior_scalar.py                                 | test_ior_scalar                                                        |      1 |       0 |        1 |
| tests/test_isfinite.py                                   | test_isfinite                                                          |      1 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor                                                              |      1 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor_scalar                                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm                                                 |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm                                                        |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_fp32_affine                                            |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_statistics                                      |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_statistics_dtype_matches_aten                          |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward                                               |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_large_m                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_output_mask                                   |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_from_forward                                  |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_fp32_statistics                                 |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_nvidia_paths                                           |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_fp32_affine_noncontiguous                              |      1 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_empty_rows                                             |      1 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                       | test_leaky_relu_backward_                                              |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_uses_process_local_lock                                  |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_replaces_inherited_lock                                  |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_fork_child_first_calls_share_one_lock                    |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_environment_controls_operator_selection                  |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_environment_matrix                                    |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_defers_missing_package_handling_to_policy             |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_public_operator_selection                                |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_registered_include_group                                 |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_legacy_fallback_honors_operator_include                           |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_expanded_request_does_not_probe_platform_package                  |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_operator_rejects_invalid_cost_model_setting               |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_disabled_flagtune_does_not_probe_platform_package                 |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled          |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_rejects_non_binary_environment_values                 |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_libtuner_switches_default_expanded_and_cost_model         |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libtuner_apply_defers_model_availability_to_policy                |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_official_triton_libtuner_uses_unadapted_routes                    |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_decorator_cascade                                                 |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_pass_kernel_arg_via_kw                                            |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_kernel_arg_apply_default                                          |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_threadsafety                                                      |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_descriptor_cache_key_uses_resolved_type                           |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_descriptor_cache_key_without_descriptor_module                    |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_model_bundle_missing_error_supports_older_flagtree                |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_without_vendor_hook                                  |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_with_hygon_backend                                   |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_normalizes_descriptor_arguments                      |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_run_normalizes_keyword_descriptors                       |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_orders_specialization_then_dns_then_constexpr        |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_buckets_integers_by_triton_width                     |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_launch_options_key_selects_compile_options               |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_run_separates_compile_options                            |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_hash_generation                                                   |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_hash_changes_when_dependency_modified                             |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled     |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_official_triton_treats_model_annotation_as_unadapted              |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_operator_fuse_invalidates_existing_dispatch_caches                |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_legacy_fallback_prunes_and_restores_tuner_state                   |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled           |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_rejects_illegal_launches                             |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_bench_treats_backend_compile_error_as_non_candidate               |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_bench_still_raises_backend_compile_error_when_strict              |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_cost_model_policy                                    |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_cost_model_retries_pruned_expanded_space                          |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_success_count_tracks_finite_uncached_benchmarks         |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol      |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_cost_model_protocol_stays_explicit                                |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_replay_fallback_reuses_event_config_cache_namespace               |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_config_cache_namespace_separates_replay_protocols                 |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_config_cache_namespace_separates_tuning_modes             |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_config_reuses_kernel_context_and_bypasses_caches        |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_run_holds_tensor_arguments_weakly                                 |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_config_rejects_released_tensor_context                  |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_libcache_vllm_signal_scenario                                     |      1 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuner_releases_input_after_failure                                |      1 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross                                                      |      1 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_noncontiguous_input_and_out                          |      1 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_rejects_different_input_ranks                        |      1 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_conjugated_view                                      |      1 |       0 |        1 |
| tests/test_linalg_householder_product.py                 | test_linalg_householder_product                                        |      1 |       0 |        1 |
| tests/test_linalg_householder_product.py                 | test_linalg_householder_product_batched                                |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_gems_path_active                                     |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_vector                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_matrix                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_batched                                              |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined                                      |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_blocked                              |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_blocked_fp64                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_matrix                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_broadcast                                            |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_tall_monolithic_edge                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_tall_blocked                                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_tall_blocked_fp64                                    |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_rank_deficient                                       |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_near_singular                                        |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_fp64                                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_driver_rejected                                      |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_degenerate                                           |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_complex_fallback                                     |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_square_wy                                            |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_square_wy_fp64                                       |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_wy                                   |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                   | test_linalg_lu_solve_backward                                          |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                   | test_linalg_lu_solve_backward_lu_only                                  |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                   | test_linalg_lu_solve_backward_b_only                                   |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                   | test_linalg_lu_solve_backward_noncontiguous                            |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                   | test_linalg_lu_solve_backward_forward_unchanged                        |      1 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                   | test_linalg_lu_solve_backward_flags                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py               | test_linalg_matrix_sqrth_backward                                      |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py               | test_linalg_matrix_sqrth_backward_noncontiguous_lower_triangle         |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py               | test_linalg_matrix_sqrth_backward_strided_grad_output                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py               | test_linalg_matrix_sqrth_backward_large_batch                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py               | test_linalg_matrix_sqrth_backward_large_complex                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py               | test_linalg_matrix_sqrth_forward_keeps_inference_path                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward                                                |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward_partial                                        |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward_loss                                           |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward_mode_r_raises                                  |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward_complete_tall_raises                           |      1 |       0 |        1 |
| tests/test_linalg_qr_backward.py                         | test_linalg_qr_backward_out_has_no_graph                               |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve                                                |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_empty                                          |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_noncontiguous_multidim_lead                    |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_recovers_known_solution                        |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_dims                                           |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_dims_defaults_to_none                          |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_dims_out_of_range                              |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_dims_duplicate                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_shape_mismatch                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_residual_is_small                              |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_singular_does_not_hang_or_crash                |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_rejects_complex                                |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_fp64_preserved                                 |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_fp64_accuracy_is_double_grade                  |      1 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                         | test_linalg_tensorsolve_autograd_input_is_detached                     |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10                                                             |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_                                                            |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_out                                                         |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_special_values                                              |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_empty                                                       |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_int_promotes_to_float                                       |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_backward                                                    |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_backward_expanded_grad                                      |      1 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_log_sigmoid.py                                | test_log_sigmoid                                                       |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_positive_definite                                          |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_batch                                                      |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_fp64_large_batch_4x4                                       |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_fp64_large_batch_4x4_nonfinite                             |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_fp64_large_batch_4x4_stable_lu                             |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_fp64_large_batch_4x4_pathological                          |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_negative_and_singular                                      |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_tiny_nonzero_pivots                                        |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_noncontiguous_and_exported_api                             |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_empty                                                      |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_rejects_complex                                            |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_rejects_autograd                                           |      1 |       0 |        1 |
| tests/test_logdet.py                                     | test_logdet_errors                                                     |      1 |       0 |        1 |
| tests/test_logspace.py                                   | test_logspace                                                          |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve                                                          |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_batch                                                    |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_broadcast                                                |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_out                                                      |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_out_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_dtype_mismatch                                           |      1 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_pivots_dtype                                             |      1 |       0 |        1 |
| tests/test_margin_ranking_loss.py                        | test_margin_ranking_loss                                               |      1 |       0 |        1 |
| tests/test_margin_ranking_loss.py                        | test_margin_ranking_loss_backward                                      |      1 |       0 |        1 |
| tests/test_masked_softmax_backward.py                    | test_masked_softmax_backward                                           |      1 |       0 |        1 |
| tests/test_matrix_power.py                               | test_matrix_power                                                      |      1 |       0 |        1 |
| tests/test_matrix_power.py                               | test_matrix_power_negative                                             |      1 |       0 |        1 |
| tests/test_matrix_power.py                               | test_matrix_power_out                                                  |      1 |       0 |        1 |
| tests/test_matrix_power.py                               | test_matrix_power_small_k                                              |      1 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward                         |      1 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d        |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out                                                        |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_range_sweep                                            |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_flat_width_limit                                       |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_oversized_flat                                         |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_oversized_flat_nan                                     |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_oversized_flat_int64_extremes                          |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_even_count_picks_lower_middle                          |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_rejects_bad_out_dtype                                  |      1 |       0 |        1 |
| tests/test_median_out.py                                 | test_median_out_rejects_cpu_out                                        |      1 |       0 |        1 |
| tests/test_miopen_batch_norm_backward.py                 | test_miopen_batch_norm_backward                                        |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_tensor                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_scalar                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_scalar_tensor                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_scalar_scalar                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_scalar_int                                             |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_scalar_int_float_scalar                                |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_scalar_bool                                            |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_scalar_scalar_float                                           |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_tensor_                                                |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_scalar_                                                |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_tensor_scalar_inplace_tuning                                  |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_broadcast_shape                                               |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_complex_complex                                               |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_complex_float_tensor                                          |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_complex_int_tensor                                            |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_complex_int_scalar                                            |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2       |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_basic                                                |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_broadcast                                            |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_noncontiguous_and_selective                          |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_mixed_dtype                                          |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_complex                                              |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_backward_fused_kernel_count                                   |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_noncontiguous_scalar_allocates_one_output                     |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_runtime_layouts_and_strided_output                            |      1 |       0 |        1 |
| tests/test_mul.py                                        | test_mul_inplace_strided_broadcast_once                                |      1 |       0 |        1 |
| tests/kunlunxin/test_linalg_svd_backward_kunlunxin.py    | test_accuracy_linalg_svd_backward_kunlunxin_tile_limit                 |      0 |       1 |        1 |
| tests/test__sparse_semi_structured_apply_dense.py        | test_dense_unaligned_mask_kl3                                          |      0 |       1 |        1 |
| tests/test_add.py                                        | test_add_backward_create_graph                                         |      0 |       1 |        1 |
| tests/test_add.py                                        | test_add_backward_layout_and_broadcast_precision                       |      0 |       1 |        1 |
| tests/test_argsort.py                                    | test_argsort_ascend_launcher_abi                                       |      0 |       1 |        1 |
| tests/test_clamp_nan.py                                  | test_hygon_clamp_contiguous_tensor_nan                                 |      0 |       1 |        1 |
| tests/test_copy_.py                                      | test_hopper_plane_copy                                                 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_registration                                   |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_repeated_labels                                |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_empty_rows                                     |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_target_views                                   |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_transposed                                     |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                             | test_cudnn_ctc_loss_kl3_buffer_limits                                  |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp16_floor_tensor_contract                                 |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp16_floor_tensor_strided_broadcast                        |      0 |       1 |        1 |
| tests/test_div.py                                        | test_div_scalar__low_precision                                         |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp64_fmod_scalar_exact                                     |      0 |       1 |        1 |
| tests/test_div.py                                        | test_ascend_fp64_div_mode_scalar_contract                              |      0 |       1 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_transposed             |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_strided_storage                                        |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_version                                                |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_inplace_autograd                                       |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_forward_ad                                             |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_rejects_before_write                                   |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_inference_rejects_before_write                         |      0 |       1 |        1 |
| tests/test_fix_.py                                       | test_fix_ascend_fp8_encodings                                          |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_alternating_views                       |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_dynamic_layout                          |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_special_values                          |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_double_input                            |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_unaligned_tail                          |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_complex                                 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_negative_view                           |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_dynamic_layout                          |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_real_special_values                     |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_wide_exponent                           |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_negative_view                           |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_double_endpoints                        |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_tensor_scalar_backward                                            |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_scalar_tensor_backward                                            |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_out_storage_and_errors                                |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_out_inference_mode                                    |      0 |       1 |        1 |
| tests/test_fmod.py                                       | test_mthreads_fmod_scalar_precision                                    |      0 |       1 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_range_fp8                                             |      0 |       1 |        1 |
| tests/test_foreach_ops.py                                | test_ascend_foreach_copy_uses_registered_provider                      |      0 |       1 |        1 |
| tests/test_foreach_ops.py                                | test_foreach_copy_grid_y_boundary                                      |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_fractional_max_pool3d_strided                                     |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_fractional_max_pool3d_empty_batch                                 |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_fractional_max_pool3d_bfloat16_interval_rounding                  |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_fractional_max_pool3d_float16_interval_rounding                   |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_fractional_max_pool3d_aten_boundary                               |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d.py                      | test_fractional_max_pool3d_negative_views                              |      0 |       1 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_2048x2048_extreme_large_size           |      0 |       1 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_4096x4096_extreme_large_size           |      0 |       1 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_5d_64x64x64_large_size                 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                | TestGridSampleExtremeSizes.test_5d_128x128x128_very_large_size         |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_accuracy                                           |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_large_weight_offset                                |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_core_api                                           |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_invalid_core_limit                                 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_core_api_unavailable                               |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_group_boundaries                                   |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_rejects_invalid_group_list_type                    |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                             | test_grouped_matmul_rejects_invalid_metadata                           |      0 |       1 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__ascend_large_grid                                      |      0 |       1 |        1 |
| tests/test_heaviside_.py                                 | test_heaviside__unsupported_dtype                                      |      0 |       1 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_noncontiguous_indices                                |      0 |       1 |        1 |
| tests/test_isfinite.py                                   | test_isfinite_ascend_large_shapes                                      |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_mthreads_outlier_mean                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_mthreads_vendor_dispatch                      |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_contract                                                |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_strides                                                 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_special_values                                          |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_real_shape                                              |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_errors                                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_exact_segments                                          |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_core_shapes                                             |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_large_normalized_extents                                |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_saved_statistics_backward                              |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator   |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_enabled_flagtree_policy_propagates_contract_failures              |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_cost_model_failures_fuse_only_auto                                |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_auto_source_failure_warns_once_retries_and_recovers               |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure      |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_flagtree_proposer_cache_tracks_resolved_model_version             |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_auto_missing_model_retries_legacy_space              |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_hopper_mm_config_compiles_without_runtime_registration            |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_mul_config_compiles_and_binds_runtime_kernels                     |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_libcache_concurrent_write_on_signal                               |      0 |       1 |        1 |
| tests/test_logdet.py                                     | test_logdet_ascend_pivot_signs                                         |      0 |       1 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_large_order                                              |      0 |       1 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_out_large_order_non_contiguous                           |      0 |       1 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_panel_ragged                                             |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward_ascend_dispatch         |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward_ascend_autograd         |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py           | test_accuracy_max_pool3d_with_indices_backward_ascend_tails            |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_mm_w8a8_int8                                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_mm_w8a8_int8_strides                                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_mm_w8a8_int8_updates                                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_mm_w8a8_int8_empty                                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_mm_w8a8_int8_reject_float                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_scaled_bias                                                       |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_scaled_empty_bias                                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_scaled_graph_bias_updates                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_scaled_validation                                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_tensor_scales_without_bias                                        |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_scaled_unaligned_weight                                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_prequantized                                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_long_k_overflow                                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_mixed_scales                                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_graph_updates                                                     |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                               | test_invalid                                                           |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_fp8                                                           |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_mthreads_fp8_overflow                                         |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_fp8_                                                          |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_contiguous_alias_expanded                                     |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_large_tensor_scalar                                           |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_large_tensor_scalar_dtypes                                    |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_large_tensor_scalar_inplace                                   |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_complex_grid_meta_review                                      |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_complex_grid_stride_review                                    |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_metax_fp8_broadcast_signed_zero                               |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_metax_fp8_scalar_signed_zero                                  |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_metax_e5m2_overflow_rounding                                  |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_outer_broadcast_survives_int_only_next_power_of_2             |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_evas_mul_wide_integer                                             |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_small_numel_wide_storage_span                                 |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_mul_wide_nd_stride_after_narrow_layout                            |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_hopper_head_mul                                                   |      0 |       1 |        1 |
| tests/test_mul.py                                        | test_train_heads                                                       |      0 |       1 |        1 |
| TOTAL                                                    |                                                                        |    829 |     130 |      959 |
|                         filepath                          |                                function                                | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_mv.py                                          | test_mv                                                                |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                          | test_mv_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                          | test_mv_backward_selective_gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                          | test_mv_backward_empty_matrix_vector_gradient_is_zero                  |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                          | test_mv_backward_single_kernel                                         |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                          | test_mv_backward_undefined_gradcheck                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                          | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                          | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                          | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                          | test_nondefault_stream                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                          | test_overload_tie_gradient                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                          | test_global_nanmedian_special_values                                   |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward_masks.py            | test_batch_norm_backward_stats_and_output_mask                         |      1 |      0 |       0 |        1 |
| tests/test_native_norm.py                                 | test_native_norm                                                       |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative_                                                         |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative__low_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py        | test_nested_tensor_from_mask_left_aligned                              |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py        | test_nested_tensor_from_mask_left_aligned_edge                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                | test_nested_view_from_buffer_copy                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                | test_nested_view_from_buffer_copy_oversized_tail                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_                                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_zero_boundary                                           |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_nan                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_inf                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_finfo_extremes                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_scalar_y                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_scalar_x                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_scalar_nan_y                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_scalar_inf_y                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                  | test_nextafter_rejects_expanding_self_                                 |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_nd.py                                 | test_nll_loss_nd_forward                                               |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_nd.py                                 | test_nll_loss_nd_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                             | test_norm_except_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                             | test_norm_except_dim_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_norm_except_dim.py                             | test_norm_except_dim_pow                                               |      1 |      0 |       0 |        1 |
| tests/test_or_tensor.py                                   | test_or_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_pad_circular.py                                | test_pad_circular                                                      |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist                                                             |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_p1                                                          |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_pinf                                                        |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_p_general                                                   |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_p0                                                          |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_p_large                                                     |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_zero_distance                                      |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_p_zero                                             |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_alternating_p_and_unaligned_input                  |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_strided_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_no_grad_path_unchanged                             |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_grad_fn_attribution                                |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_single_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_second_order_matches_aten                          |      1 |      0 |       0 |        1 |
| tests/test_pdist.py                                       | test_pdist_backward_torch_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_nondefault_stream                                                 |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_invalid_pixel_shuffle_parameters                                  |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_pixel_shuffle_factors_and_leading_strides                         |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                      | test_pixel_shuffle_input_mutation                                      |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_accuracy_poisson_nll_loss                                         |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_accuracy_poisson_nll_loss_broadcast_noncontiguous                 |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_accuracy_poisson_nll_loss_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_accuracy_poisson_nll_loss_boundary                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_mixed_dtype_promotion                            |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_mixed_dtype_exceptions                           |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_bool_input_nonlog_rejected                       |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_complex_target_full_rejected                     |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_invalid_broadcast                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_special_eps                                      |      1 |      0 |       0 |        1 |
| tests/test_poisson_nll_loss.py                            | test_poisson_nll_loss_reduction_boundary                               |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_nondefault_stream                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_scalar_forward_preserves_upstream_nan_semantics                   |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_scalar_backward_native_cuda_rounding                              |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_inference_bypasses_autograd_function                              |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_backward_zero_and_negative_base                                   |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_pow_tensor_single_required_gradient_and_broadcast                 |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_pow_repeated_vjp_with_changing_grad_layout                        |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                | test_large_double_gradient                                             |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put_                                                              |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__negative_index                                               |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__non_contiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__non_contiguous_narrow_accumulate                             |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__index_source_diff_shapes                                     |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__integer                                                      |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__accumulate_duplicates                                        |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__dtypes                                                       |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__narrow_int_accumulate_wraparound                             |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__bool_accumulate_is_logical_or                                |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__high_rank                                                    |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__empty_self_raises                                            |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__empty_index_is_noop                                          |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__index_out_of_range                                           |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__index_boundary_valid                                         |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__device_mismatch_raises                                       |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__index_dtype_and_numel_raise                                  |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__expanded_self_raises                                         |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__aliased_index_or_source_raises                               |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__interleaved_views_allowed                                    |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__disjoint_views_same_storage                                  |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__strided_source                                               |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__strided_index                                                |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__transposed_index_and_source                                  |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__view_of_larger_storage                                       |      1 |      0 |       0 |        1 |
| tests/test_put_.py                                        | test_put__complex32_rejected                                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                              | test_accuracy_quantized_lstm                                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                              | test_accuracy_quantized_lstm_bidirectional                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                              | test_accuracy_quantized_lstm_no_bias                                   |      1 |      0 |       0 |        1 |
| tests/test_randint_like.py                                | test_randint_like                                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py                   | test_reflection_pad3d_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_renorm_.py                                     | test_renorm_                                                           |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward_rejects_mismatched_leading_shape       |      1 |      0 |       0 |        1 |
| tests/test_resize_output.py                               | test_resize_output                                                     |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                    | test_rnn_tanh_forward_modes                                            |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                    | test_rnn_tanh_comprehensive_forward_shapes                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                    | test_rnn_tanh_large_hidden                                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                    | test_rnn_tanh_dropout_one                                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                    | test_rnn_tanh_data                                                     |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                    | test_rnn_tanh_data_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                               | test_rowwise_prune                                                     |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                               | test_rowwise_prune_all_kept                                            |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                               | test_rowwise_prune_none_kept                                           |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_backward_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_backward_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                        | test_rsub_backward_mixed_dtype_broadcast                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_gqa                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_broadcast_heads                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_legacy_positional_scale         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_empty_heads                     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_empty_grid                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_invalid_gqa                     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_flaggems_sdpa_math_dispatch_gqa                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_import_enumerates_all_cases_without_device_calls                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_ascend_known_fnuz_conversion_is_unsupported                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_unrelated_compiler_errors_are_not_skipped                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_metax_known_native_rowwise_rejection                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_other_native_errors_are_not_skipped                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_resource_and_unknown_errors_propagate                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                   | test_unselected_tests_do_not_probe                                     |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_nan_inf                                       |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_sorter                                        |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_tensor_out                                           |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_scalar_out                                           |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_byte_boundaries                                      |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_scalar_byte_boundaries                               |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_strided                                  |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_noncontiguous                            |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_sparse_coo                               |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_sparse_compressed                        |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_matches_reference_table                  |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_fresh_storage_and_resize_independence    |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_device_is_cpu_for_cuda_input             |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_quantized_and_pinned                     |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_disjoint_from_native_neighbors           |      1 |      0 |       0 |        1 |
| tests/test_shape_as_tensor.py                             | test_accuracy_shape_as_tensor_dispatch_sentinel                        |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                         | test_sin                                                               |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                         | test_sin_                                                              |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_basic                                                  |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_default_args                                           |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_negative_start_end                                     |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_step                                                   |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_edge_cases                                             |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_negative_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_int_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_all_dtypes                                             |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_float8_bitwise                                         |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_complex                                                |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_lazy_conj_neg                                          |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_non_contiguous_input                                   |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_invalid_args                                           |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_vs_aten_all_dtypes                                 |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_mismatched_size                                    |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_dtype_mismatch                                     |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_device_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_overlapping                                        |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_internal_overlap                                   |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_out_non_contiguous_input                               |      1 |      0 |       0 |        1 |
| tests/test_slice_copy.py                                  | test_slice_copy_int64_index                                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d                                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_geometry                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_int_vs_triple_args                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_unbatched_input                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_out                                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_out_unbatched                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_empty_output                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_empty_batch                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_zero_in_channels                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_invalid_arguments                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                         | test_slow_conv_dilated3d_deep_fp32_contraction                         |      1 |      0 |       0 |        1 |
| tests/test_sobol_engine_ff_.py                            | test_sobol_engine_ff_                                                  |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_softshrink_boundaries                                             |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_backward_mixed_dtype_contract                                     |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_backward_integral_promotion                                       |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_backward_scalar_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_registered_backward_schema                                        |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_out_partial_overlap                                               |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_pointwise_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                         | test_native_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                    | test_sparse_bsc_tensor_unsafe                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                    | test_sparse_bsc_tensor_unsafe_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                    | test_sparse_bsc_tensor_unsafe_skips_index_validation                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py                 | test_sparse_coo_tensor_with_dims                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py                 | test_sparse_coo_tensor_with_dims_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py                 | test_sparse_coo_tensor_with_dims_default_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py                 | test_sparse_coo_tensor_with_dims_out                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py                 | test_sparse_coo_tensor_with_dims_rejects_bad_layout                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py                 | test_sparse_coo_tensor_with_dims_rejects_size_mismatch                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_sparse_self                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_nan_inf                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_shape_mismatch                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_rejects_dense_mask                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_mask.py                                 | test_sparse_mask_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py               | test_sparse_sampled_addmm_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py               | test_sparse_sampled_addmm_backward_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py               | test_sparse_sampled_addmm_backward_needs_input_grad                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py               | test_sparse_sampled_addmm_backward_batched_csr_non_contiguous          |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py               | test_sampled_addmm_structural_mask_dispatch                            |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                           | test_backend_overrides_existing_export                                 |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                           | test_backend_adds_declared_name                                        |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                           | test_backend_internal_function_is_not_exported                         |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                           | test_declared_exports_ignores_wildcard                                 |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py              | test_special_chebyshev_polynomial_u                                    |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py              | test_special_chebyshev_polynomial_u_small_int                          |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py              | test_special_chebyshev_polynomial_u_tensor_n                           |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py              | test_special_chebyshev_polynomial_u_guard_scalar                       |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py              | test_special_chebyshev_polynomial_u_guard_tensor                       |      1 |      0 |       0 |        1 |
| tests/test_special_expit.py                               | test_special_expit                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                  | test_special_i1                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                  | test_special_i1_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_multi_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_single_element                                  |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_large_values                                    |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_negative_large_values                           |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_all_negative_inf                                |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_zeros                                           |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                           | test_special_logsumexp_extreme_mixed                                   |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_midpoints                                           |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_decimals                                            |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                               | test_special_round_out_decimals                                        |      1 |      0 |       0 |        1 |
| tests/test_special_softmax.py                             | test_special_softmax                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_softmax.py                             | test_special_softmax_with_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy                                               |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_noncontiguous_input                           |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_strided_input                                 |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_high_rank_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_broadcast_input                               |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_storage_offset                                |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_independent_storage                           |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_tail_chunk                                    |      1 |      0 |       0 |        1 |
| tests/test_split_copy.py                                  | test_accuracy_split_copy_error_paths                                   |      1 |      0 |       0 |        1 |
| tests/test_squeeze_copy.py                                | test_squeeze_copy                                                      |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_std_backward.py                                | test_std_backward_cpu_scope                                            |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_zero_grad                                            |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_scalar_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_invalid_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_sum_backward.py                                | test_sum_backward_cpu_scope                                            |      1 |      0 |       0 |        1 |
| tests/test_sym_size.py                                    | test_sym_size                                                          |      1 |      0 |       0 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_fwd                                                    |      1 |      0 |       0 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_fwd_n1                                                 |      1 |      0 |       0 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_bwd                                                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                        | test_thnn_fused_lstm_cell                                              |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                        | test_thnn_fused_lstm_cell_with_bias                                    |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_dense_layout                                    |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_cross_dtype_cast                                |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_ignores_input_metadata                          |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_grad_view                                       |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_cast_boundaries                                 |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_input                                    |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_uncoalesced                              |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_empty_domain                             |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_sparse_compressed                               |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_masked_grad_integer                             |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_masked_grad_dense_input                         |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_rejects_non_tensor_grad                         |      1 |      0 |       0 |        1 |
| tests/test_to_dense_backward.py                           | test_to_dense_backward_rejects_invalid_masked_grad                     |      1 |      0 |       0 |        1 |
| tests/test_trace_backward.py                              | test_trace_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_transpose                               |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_unitriangular                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_single_output                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_autograd_path                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_zero_clone_grad                         |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_triangular_solve_backward.py                   | test_triangular_solve_backward_rejects_nonsquare                       |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide                                                       |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_broadcast_singleton_axis                              |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_inplace_router_normalization                          |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_                                                      |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_scalar_                                        |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_dispatch                                       |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                                 | test_true_divide_tensor_inplace_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_unfold_copy.py                                 | test_unfold_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_int                                        |      1 |      0 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_float                                      |      1 |      0 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_edge                                       |      1 |      0 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                      | test_unique_dim_consecutive_wide_rows                                  |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_masked_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_index_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_current_stream_and_hooks                                 |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_negative_indices_value_gradients                                  |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_edges                                |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_resize                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_errors                    |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_invalid                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_scale_contract                       |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_deterministic                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_clamped_scale_cpu_reference          |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_channels_last             |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_channels_last_cache_reuse            |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_grad_input_channels_last_cache_reuse |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_fp64_opmath                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_nonfinite_cpu_reference              |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_extreme_positive_scales              |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest3d.py                          | test_upsample_nearest3d                                                |      1 |      0 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                        | test_upsample_trilinear3d                                              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args                                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_invalid_indices                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_batched_invalid_indices           |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_zero_rows_nonzero_nnz             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_zero_rows_invalid_bounds          |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_int32_overflow                    |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_meta                              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_invalid_metadata                  |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_csr_tensor_args.py             | test_validate_sparse_csr_tensor_args_dispatch                          |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean                                                          |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_operator_contract_var_mean_partial_precision                      |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_large_partial_precision_and_gradient                     |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_backward_centered_partial_coordinates                    |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_backward_short_center_zero_offset                        |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_operator_contract_var_mean_strided_fp64                           |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_welford_empty_partial_identity                           |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_operator_contract_var_mean_empty_and_scalar                       |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_normalizes_dims                                          |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_host_rejects_invalid_dims                                |      1 |      0 |       0 |        1 |
| tests/test_var_mean.py                                    | test_var_mean_host_rejects_unsupported_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_view_copy.py                                   | test_view_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_large_reduction                                    |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_closed_form                                        |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_all_true_or_false                                  |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_stride_zero_grad                                   |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_zero_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_rejects_non_bool_condition                         |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_inplace_operand                                    |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_forward_backward_reaches_gems                               |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_forward_only_condition_has_no_grad                          |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_keeps_cpu_autograd                                 |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_same_shape_stride_zero_operand_values              |      1 |      0 |       0 |        1 |
| tests/test_where_backward.py                              | test_where_backward_transposed_operand_values                          |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero                                                              |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_                                                             |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero__non_contiguous_view                                         |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_is_functional                                                |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero_out_resizes_and_preserves_strided_storage                    |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero__int64_column_slice                                          |      1 |      0 |       0 |        1 |
| tests/test_zero.py                                        | test_zero__float32_multi_column_slice                                  |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                   | test_negative__fp8                                                     |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_shapes                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_dtypes                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_dst_types                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_scale_alg                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_block_sizes                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_batched_input                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_correctness_boundary_blocks                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_scale_shape                                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_should_use_triton_returns_bool                                    |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_pick_rows_valid                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_plan_reuse                                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_plan_repr                                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_plan_shape_mismatch_raises                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_invalid_dst_type_raises                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_invalid_scale_alg_raises                                          |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_invalid_block_size_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_invalid_round_mode_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_invalid_axis_raises                                               |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_1d_input_raises                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_non_contiguous_input                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_output_dtype_fp8_e4m3                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_output_dtype_fp8_e5m2                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_output_shape                                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                        | test_output_device                                                     |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_gate_engages                                        |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_gate_defers                                         |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_gate_limits_follow_element_width                    |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax                                                     |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_out                                                 |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_half_to_float                                       |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_neg_inf                                             |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_at_row_cap                                          |      0 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                               | test_rdna4_softmax_non_contiguous                                      |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                        | test_evas_rsub_wide_integer                                            |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm                                                         |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_out                                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_empty                                                   |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_schema                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_fast_route                                              |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                   | test_scaled_mm_descriptor_dtype_switch                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_2d                                  |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_lengths                             |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_1d                                  |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_out                                 |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_noncontiguous_out                   |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_staged_fallback                            |      0 |      0 |       1 |        1 |
| tests/test_searchsorted.py                                | test_searchsorted_kunlunxin_mixed_dtype                                |      0 |      0 |       1 |        1 |
| tests/test_softshrink_backward.py                         | test_backward_input_device_guard                                       |      0 |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py              | test_special_chebyshev_polynomial_u_rejects_fp8                        |      0 |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_fwd_vs_te                                              |      0 |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                                  | test_te_rmsnorm_bwd_vs_te                                              |      0 |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py                | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |      0 |       1 |        1 |
| tests/test_std_backward.py                                | test_std_backward_complex                                              |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                        |    405 |      1 |      53 |      459 |
