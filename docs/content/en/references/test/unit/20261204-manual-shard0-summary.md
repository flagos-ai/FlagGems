|                       filepath                       |                                function                                | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/core/test_benchmark_case_contract.py           | test_case_list_contract_excludes_private_materialization_state         |      1 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py           | test_shapes_and_parameters_roundtrip                                   |      1 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py           | test_metadata_does_not_silently_stringify_non_json_objects             |      1 |       0 |        1 |
| tests/core/test_benchmark_case_contract.py           | test_plan_defaults_are_not_shared                                      |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_measurement_preserves_native_execution_and_skip_contract          |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_named_binding_handles_default_parameters                          |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_no_baseline_does_not_describe_inputs_or_query_device              |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_real_tensor_descriptors_keep_layout_nested_roles_and_mixed_dtypes |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_pytest_option_loads_baseline_and_can_reset_to_disabled            |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_scheduler_passes_absolute_baseline_path_as_one_shell_argument     |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_scheduler_imports_shared_report_parser                            |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_factory_benchmark_passes_target_device_to_external_matching       |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_device_objects_are_described_without_allocating_on_an_accelerator |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_argsort_subclass_accepts_dtype_in_both_runners                    |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_blas_serial_and_worker_run_apply_external_baseline                |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_blas_subprocess_forwards_baseline_and_preserves_worker_result     |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_blas_paired_inputs_match_native_abi_before_timing                 |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_blas_external_miss_retains_native_result                          |      1 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py         | test_named_metadata_missing_default_parameter_keeps_native_ratio       |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_stable_state_skips_mode_resolution_and_device_changes_recheck     |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_expired_auto_failure_invalidates_dispatch_even_after_idle         |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_environment_changes_recheck_and_removal_restores_state            |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_changed_mode_clears_compiled_entries                              |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_failed_resolution_is_not_cached                                   |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_api_include_state_and_registry_changes_invalidate                 |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_live_mode_switches_preserve_default_cost_and_expanded             |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_invalid_live_setting_raises_until_fixed                           |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_explicit_default_ignores_irrelevant_model_and_include_changes     |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_model_source_is_not_a_mode_selection_dependency                   |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_auto_fuse_invalidates_all_entries_for_the_same_model              |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_                                                   |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_default_params                                     |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_inplace_semantics                                  |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_value_range                                        |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_batched_key                                        |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_stream_continuity                                  |      1 |       0 |        1 |
| tests/test__philox_uniform_.py                       | test_philox_uniform_large_offset                                       |      1 |       0 |        1 |
| tests/test_acos_.py                                  | test_acos_                                                             |      1 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py           | test_adaptive_max_pool3d_backward                                      |      1 |       0 |        1 |
| tests/test_addmv_.py                                 | test_addmv_                                                            |      1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py               | test_attention_mask_broadcast                                          |      1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py               | test_attention_mask_broadcast_graph                                    |      1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py               | test_attention_mask_broadcast_gqa                                      |      1 |       0 |        1 |
| tests/test_asinh.py                                  | test_asinh                                                             |      1 |       0 |        1 |
| tests/test_asinh.py                                  | test_asinh_various_sizes                                               |      1 |       0 |        1 |
| tests/test_asinh.py                                  | test_asinh_edge_cases                                                  |      1 |       0 |        1 |
| tests/test_asinh.py                                  | test_asinh_empty_tensor                                                |      1 |       0 |        1 |
| tests/test_asinh.py                                  | test_accuracy_asinh_out                                                |      1 |       0 |        1 |
| tests/test_asinh.py                                  | test_asinh_                                                            |      1 |       0 |        1 |
| tests/test_batch_norm.py                             | test_native_batch_norm                                                 |      1 |       0 |        1 |
| tests/test_batch_norm.py                             | test_batch_norm                                                        |      1 |       0 |        1 |
| tests/test_batch_norm.py                             | test_batch_norm_backward                                               |      1 |       0 |        1 |
| tests/test_bernoulli.py                              | test_bernoulli_                                                        |      1 |       0 |        1 |
| tests/test_bernoulli.py                              | test_bernoulli_various_p                                               |      1 |       0 |        1 |
| tests/test_bernoulli.py                              | test_bernoulli                                                         |      1 |       0 |        1 |
| tests/test_bitwise_not.py                            | test_bitwise_not                                                       |      1 |       0 |        1 |
| tests/test_bitwise_not.py                            | test_bitwise_not_                                                      |      1 |       0 |        1 |
| tests/test_block_diag.py                             | test_accuracy_block_diag                                               |      1 |       0 |        1 |
| tests/test_block_diag.py                             | test_accuracy_block_diag_square                                        |      1 |       0 |        1 |
| tests/test_block_diag.py                             | test_accuracy_block_diag_1d_and_scalar                                 |      1 |       0 |        1 |
| tests/test_foreach_sign_special_values.py            | test_sign_special_values                                               |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_csr                                          |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_bsr                                          |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_mutation_through_view                        |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_unsupported_layouts                          |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_dispatch_stability                           |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_dispatch_sentinel                            |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_int32_indices                                |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_batched                                      |      1 |       0 |        1 |
| tests/test_col_indices.py                            | test_accuracy_col_indices_empty_csr                                    |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr                                   |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_out_int32_grid                    |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_scalar_input                      |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_offset_view                       |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_out                               |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_out_offset_view                   |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_rejects_non_vector                |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_rejects_unsupported_dtype         |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_rejects_negative_size             |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_rejects_invalid_size              |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_rejects_invalid_out_int32         |      1 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py        | test_convert_indices_from_coo_to_csr_rejects_out_dtype_mismatch        |      1 |       0 |        1 |
| tests/test_corrcoef.py                               | test_corrcoef                                                          |      1 |       0 |        1 |
| tests/test_corrcoef.py                               | test_corrcoef_1d                                                       |      1 |       0 |        1 |
| tests/test_corrcoef.py                               | test_corrcoef_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                     | test_cross_entropy_loss_indices                                        |      1 |       0 |        1 |
| tests/test_cross_entropy_loss.py                     | test_cross_entropy_loss_probabilities                                  |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod                                                           |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_dtype                                                     |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_low_precision_multitile                                   |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace                                                   |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace_long_row_int16                                    |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace_low_precision_multitile                           |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace_non_contiguous_tile_boundary                      |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace_dtype_mismatch                                    |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_inplace_bool_unsupported                                  |      1 |       0 |        1 |
| tests/test_cumprod.py                                | test_cumprod_backward                                                  |      1 |       0 |        1 |
| tests/test_column_stack.py                           | test_column_stack                                                      |      1 |       0 |        1 |
| tests/test_column_stack.py                           | test_column_stack_out                                                  |      1 |       0 |        1 |
| tests/test_column_stack.py                           | test_exception_column_stack                                            |      1 |       0 |        1 |
| tests/test_dropout.py                                | test_dropout                                                           |      1 |       0 |        1 |
| tests/test_dropout.py                                | test_native_dropout_backward                                           |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                   | test_embedding_spmdm_grad_matches_reference                            |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                   | test_embedding_spmdm_grad_noncontiguous_inputs                         |      1 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                   | test_embedding_spmdm_grad_validation                                   |      1 |       0 |        1 |
| tests/test_euclidean_dist.py                         | test_euclidean_dist                                                    |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_value_range                     |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_dim                             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_structure                       |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_special_values                  |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_out                             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_rejects_dtype                   |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_rejects_dim                     |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_rejects_dense_input             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test__sparse_log_softmax_backward_data_rejects_mixed_dtype             |      1 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py      | test_sparse_log_softmax_backward_data_dispatch                         |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout_                                            |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout__identity                                   |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout__p_one_special_values                       |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout__empty_returns_input                        |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout__noncontiguous                              |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout__invalid_probability                        |      1 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                 | test_feature_alpha_dropout__requires_two_dimensions                    |      1 |       0 |        1 |
| tests/test_fix.py                                    | test_fix                                                               |      1 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py             | test_cudnn_convolution_backward                                        |      1 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py             | test_cudnn_convolution_backward_shape_and_dtype                        |      1 |       0 |        1 |
| tests/test_can_cast.py                               | test_can_cast_category_boundaries                                      |      1 |       0 |        1 |
| tests/test_can_cast.py                               | test_can_cast_full_dtype_grid                                          |      1 |       0 |        1 |
| tests/test_can_cast.py                               | test_can_cast_registered_on_composite_key                              |      1 |       0 |        1 |
| tests/test_batch_norm_impl_index.py                  | test__batch_norm_impl_index                                            |      1 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                     | test_fused_add_rms_norm                                                |      1 |       0 |        1 |
| tests/test_atan_backward.py                          | test_atan_backward                                                     |      1 |       0 |        1 |
| tests/test_atan_backward.py                          | test_backward_real_dispatch                                            |      1 |       0 |        1 |
| tests/test_atan_backward.py                          | test_backward_uses_gems_compute                                        |      1 |       0 |        1 |
| tests/test_atan_backward.py                          | test_backward_cached_launch_stream_and_fresh_values                    |      1 |       0 |        1 |
| tests/test_atan_backward.py                          | test_backward_keeps_first_order_contract                               |      1 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd                                                               |      1 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_out                                                           |      1 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_special_values                                                |      1 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_empty                                                         |      1 |       0 |        1 |
| tests/test_gcd.py                                    | test_gcd_noncontiguous_broadcast                                       |      1 |       0 |        1 |
| tests/test_glu_backward_jvp.py                       | test_glu_backward_jvp                                                  |      1 |       0 |        1 |
| tests/test_glu_backward_jvp.py                       | test_glu_backward_jvp_broadcast_dgrad                                  |      1 |       0 |        1 |
| tests/test_group_norm.py                             | test_native_group_norm                                                 |      1 |       0 |        1 |
| tests/test_group_norm.py                             | test_group_norm                                                        |      1 |       0 |        1 |
| tests/test_group_norm.py                             | test_group_norm_backward                                               |      1 |       0 |        1 |
| tests/test_hardshrink.py                             | test_hardshrink                                                        |      1 |       0 |        1 |
| tests/test_hardshrink.py                             | test_hardshrink_out                                                    |      1 |       0 |        1 |
| tests/test_hardtanh_backward.py                      | test_hardtanh_backward                                                 |      1 |       0 |        1 |
| tests/test_nested_from_padded.py                     | test_nested_from_padded                                                |      1 |       0 |        1 |
| tests/test_nested_from_padded.py                     | test_nested_from_padded_fuse_transform_0213                            |      1 |       0 |        1 |
| tests/test_nested_from_padded.py                     | test_nested_from_padded_int_dtypes                                     |      1 |       0 |        1 |
| tests/test_nested_from_padded.py                     | test_nested_from_padded_non_contiguous_input                           |      1 |       0 |        1 |
| tests/test_nested_from_padded.py                     | test_nested_from_padded_all_padding                                    |      1 |       0 |        1 |
| tests/test_hypot_.py                                 | test_hypot_                                                            |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_generic_and_cached_binding_agree                                  |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_current_tensors_and_unspecialized_values_are_not_frozen           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_defaults_and_explicit_keyword_values_share_correct_plan           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_unspecialized_integer_width_matches_generic                       |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_cached_binding_preserves_backend_tensor_specialization            |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_custom_constexpr_uses_generic_fallback                            |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_hooks_receive_current_arguments                                   |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_replaced_kernel_cache_entry_refreshes_launch_constants            |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_launch_plan_does_not_retain_input_tensors                         |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_offline_benchmark_clear_also_releases_launch_plans                |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_cached_binding_requires_explicit_opt_in                           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_unsupported_triton_uses_generic_binding                           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_disabled_binding_does_not_enter_fast_path                         |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_cold_launch_uses_generic_path                                     |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_cached_binding_preserves_custom_specialization_key                |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_binding_plans_are_scoped_to_device                                |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                | test_mode_change_clears_cached_binding_plans                           |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py           | test_adaptive_avg_pool3d_backward_grad_input                           |      1 |       0 |        1 |
| tests/test_gelu_and_mul.py                           | test_gelu_and_mul                                                      |      1 |       0 |        1 |
| tests/test_frexp.py                                  | test_frexp                                                             |      1 |       0 |        1 |
| tests/test_frexp.py                                  | test_frexp_backward                                                    |      1 |       0 |        1 |
| tests/test_frexp.py                                  | test_frexp_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_frexp.py                                  | test_frexp_backward_expanded_grad                                      |      1 |       0 |        1 |
| tests/test_frexp.py                                  | test_frexp_backward_dispatch_registration                              |      1 |       0 |        1 |
| tests/test_frexp.py                                  | test_frexp_backward_float64_unsupported                                |      1 |       0 |        1 |
| tests/test_hspmm.py                                  | test_hspmm_accuracy                                                    |      1 |       0 |        1 |
| tests/test_hspmm.py                                  | test_hspmm_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_hspmm.py                                  | test_hspmm_uncoalesced_input                                           |      1 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal_                                                       |      1 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal_scalar_                                                |      1 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal__byte                                                  |      1 |       0 |        1 |
| tests/test_less_equal_.py                            | test_less_equal_scalar__byte                                           |      1 |       0 |        1 |
| tests/test_linalg_cond.py                            | test_linalg_cond                                                       |      1 |       0 |        1 |
| tests/test_linalg_cond.py                            | test_linalg_cond_with_p                                                |      1 |       0 |        1 |
| tests/test_linalg_cond.py                            | test_linalg_cond_svd                                                   |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_gems_path_active                                     |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_vector                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_matrix                                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_batched                                              |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined                                      |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_blocked                              |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_blocked_fp64                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_matrix                               |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_broadcast                                            |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_tall_monolithic_edge                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_tall_blocked                                         |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_tall_blocked_fp64                                    |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_rank_deficient                                       |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_near_singular                                        |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_fp64                                                 |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_driver_rejected                                      |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_degenerate                                           |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_complex_fallback                                     |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_square_wy                                            |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_square_wy_fp64                                       |      1 |       0 |        1 |
| tests/test_linalg_lstsq.py                           | test_linalg_lstsq_underdetermined_wy                                   |      1 |       0 |        1 |
| tests/test_arccos.py                                 | test_arccos                                                            |      1 |       0 |        1 |
| tests/test_arccos.py                                 | test_arccos_                                                           |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor                                 |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_float_zero_points               |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_noncontiguous                   |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_empty                           |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_float_input                     |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_unsupported_dtype               |      1 |       0 |        1 |
| tests/test_fmod_.py                                  | test_fmod_                                                             |      1 |       0 |        1 |
| tests/test_margin_ranking_loss.py                    | test_margin_ranking_loss                                               |      1 |       0 |        1 |
| tests/test_margin_ranking_loss.py                    | test_margin_ranking_loss_backward                                      |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim                                                        |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_keepdim_shapes                                         |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_ties                                                   |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_strided_nonlast_reduction                              |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_even_count_picks_lower_middle                          |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_propagates_nan                                         |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_scalar_input                                           |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_empty_reduction_dim_raises                             |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_empty_but_nonzero_reduction                            |      1 |       0 |        1 |
| tests/test_median_dim.py                             | test_median_dim_named_dim_preserves_names                              |      1 |       0 |        1 |
| tests/test_logical_xor_.py                           | test_logical_xor_                                                      |      1 |       0 |        1 |
| tests/test_logical_xor_.py                           | test_logical_xor_bool_scalar                                           |      1 |       0 |        1 |
| tests/test_logical_xor_.py                           | test_logical_xor_broadcast                                             |      1 |       0 |        1 |
| tests/test_logical_xor_.py                           | test_logical_xor_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                    | test_linalg_lu_factor_ex                                               |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                    | test_linalg_lu_factor_ex_check_errors                                  |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                    | test_linalg_lu_factor_ex_singular                                      |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                    | test_linalg_lu_factor_ex_zero_pivot                                    |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                    | test_linalg_lu_factor_ex_check_errors_raises                           |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                    | test_linalg_lu_factor_ex_out                                           |      1 |       0 |        1 |
| tests/test_masked_scatter_backward.py                | test_accuracy_masked_scatter_backward                                  |      1 |       0 |        1 |
| tests/test_matrix_exp.py                             | test_linalg_matrix_exp                                                 |      1 |       0 |        1 |
| tests/test_matrix_exp.py                             | test_linalg_matrix_exp_batch                                           |      1 |       0 |        1 |
| tests/test_matrix_exp.py                             | test_linalg_matrix_exp_identity                                        |      1 |       0 |        1 |
| tests/test_matrix_exp.py                             | test_linalg_matrix_exp_zero                                            |      1 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py       | test_accuracy_max_pool3d_with_indices_backward                         |      1 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py       | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d        |      1 |       0 |        1 |
| tests/test_ilshift.py                                | test_ilshift                                                           |      1 |       0 |        1 |
| tests/test_ilshift.py                                | test_ilshift_int8                                                      |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices                                                      |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_bsr                                                  |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_batched                                              |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_int32_buffer                                         |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_alias_and_mutation                                   |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_dispatch_stability                                   |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_dispatch_sentinel                                    |      1 |       0 |        1 |
| tests/test_crow_indices.py                           | test_crow_indices_unsupported_layout_raises                            |      1 |       0 |        1 |
| tests/test_add_relu.py                               | test_add_relu                                                          |      1 |       0 |        1 |
| tests/test_nan_to_num.py                             | test_nan_to_num                                                        |      1 |       0 |        1 |
| tests/test_native_batch_norm_legit_functional.py     | test_native_batch_norm_legit_functional                                |      1 |       0 |        1 |
| tests/test_ge.py                                     | test_ge                                                                |      1 |       0 |        1 |
| tests/test_ge.py                                     | test_ge_scalar                                                         |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured                                         |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_strided                                 |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_special_values                          |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_rank                            |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_dtype                           |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_geometry                        |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_pattern                         |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_non_tensor                      |      1 |       0 |        1 |
| tests/test_new_ones.py                               | test_new_ones                                                          |      1 |       0 |        1 |
| tests/test_new_ones.py                               | test_new_ones_different_size                                           |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                      | test_backward                                                          |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                      | test_dispatch_and_compute                                              |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                      | test_saved_hooks_and_fresh_data                                        |      1 |       0 |        1 |
| tests/test_nll_loss_backward.py                      | test_nondefault_stream                                                 |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                        | test_norm_except_dim                                                   |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                        | test_norm_except_dim_dim                                               |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                        | test_norm_except_dim_pow                                               |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv                                                        |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_empty                                                  |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_round_trip                                             |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_row_swap_pivoting                                      |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_batch_independence                                     |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_binds_single_argument                                  |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_invalid_shape                                          |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_rejects_low_precision                                  |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_singular_does_not_hang_or_crash                        |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_rejects_complex                                        |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_fp64_preserved                                         |      1 |       0 |        1 |
| tests/test_linalg_inv.py                             | test_linalg_inv_autograd_input_is_detached                             |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                   | test_pack_padded_sequence                                              |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                   | test_pack_padded_sequence_ragged_lengths                               |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_registers_operators_to_torch_ops_namespace                        |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_idempotent_multiple_calls                                         |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_callable                                             |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_with_clamp_callable                                  |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_rms_norm_callable                                                 |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_dtypes                                               |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_shapes                                               |      1 |       0 |        1 |
| tests/test_pin_memory.py                             | test_pin_memory                                                        |      1 |       0 |        1 |
| tests/test_pin_memory.py                             | test_pin_memory_registered_on_composite_key                            |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss                                         |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss_broadcast_noncontiguous                 |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss_empty                                   |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss_boundary                                |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_mixed_dtype_promotion                            |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_mixed_dtype_exceptions                           |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_bool_input_nonlog_rejected                       |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_complex                                          |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_complex_target_full_rejected                     |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_invalid_broadcast                                |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_special_eps                                      |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_reduction_boundary                               |      1 |       0 |        1 |
| tests/test_quantile.py                               | test_quantile                                                          |      1 |       0 |        1 |
| tests/test_quantile.py                               | test_quantile_dim                                                      |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod                                                   |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_ignores_unstored_zeros                            |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_stored_zero_wins                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_empty_input                                       |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_dtype                                             |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_unsorted_columns                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_empty_rows_and_columns                            |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_out                                               |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                        | test_sparse_csr_prod_rejects_bad_request                               |      1 |       0 |        1 |
| tests/test_randn_like.py                             | test_randn_like                                                        |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d                                                  |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d_list_padding                                     |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d_empty_padding                                    |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d_3d_input                                         |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d_out                                              |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d_out_3d_input                                     |      1 |       0 |        1 |
| tests/test_reflection_pad2d.py                       | test_reflection_pad2d_out_empty_padding                                |      1 |       0 |        1 |
| tests/test_remainder.py                              | test_remainder                                                         |      1 |       0 |        1 |
| tests/test_remainder.py                              | test_remainder_                                                        |      1 |       0 |        1 |
| tests/test_remainder.py                              | test_remainder_scalar                                                  |      1 |       0 |        1 |
| tests/test_remainder.py                              | test_remainder_scalar_                                                 |      1 |       0 |        1 |
| tests/test_remainder.py                              | test_remainder_scalar_tensor                                           |      1 |       0 |        1 |
| tests/test_replication_pad2d_backward.py             | test_replication_pad2d_backward                                        |      1 |       0 |        1 |
| tests/test_replication_pad2d_backward.py             | test_replication_pad2d_backward_grad_input                             |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_grow                                        |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_identity                                    |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_to_dense_dims                         |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_change_dims                           |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_nonempty_dense_template_raises              |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_shrink_raises                               |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__unsupported_layouts                             |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__storage_alias                                   |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__hybrid                                          |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell                                            |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell_non_contiguous                             |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell_zero_sized                                 |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell_invalid_input                              |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell_complex_rejected                           |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell_autograd_graph                             |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                          | test_accuracy_rnn_tanh_cell_keyword_arguments                          |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_csc                                              |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_bsc                                              |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_batched                                          |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_wrong_layout                                     |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out                                              |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out_non_contiguous                               |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out_resize                                       |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out_dtype_mismatch_raises                        |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt                                                             |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_                                                            |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math                                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_gqa                             |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa     |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_broadcast_heads                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_legacy_positional_scale         |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_empty_heads                     |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast   |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_scaled_dot_product_attention_math_invalid_gqa                     |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py      | test_flaggems_sdpa_math_dispatch_gqa                                   |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_explicit_size                                   |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_infer_size                                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_infer_size_trailing_empty_columns               |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_aliases_values                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_rejects_dtype_mismatch                          |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_autograd_flows_into_values                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_infer_size_scans_past_the_grid_cap              |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                      | test_sparse_csr_tensor_infer_size_falls_back_on_unreducible_inputs     |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy                                              |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_noncontiguous_input                          |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_strided_input                                |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_broadcast_input                              |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_storage_offset                               |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_independent_storage                          |      1 |       0 |        1 |
| tests/test_select_copy.py                            | test_accuracy_select_copy_error_paths                                  |      1 |       0 |        1 |
| tests/test_le.py                                     | test_le                                                                |      1 |       0 |        1 |
| tests/test_le.py                                     | test_le_scalar                                                         |      1 |       0 |        1 |
| tests/test_le.py                                     | test_le_backward_non_differentiable                                    |      1 |       0 |        1 |
| tests/test_slice_backward.py                         | test_slice_backward                                                    |      1 |       0 |        1 |
| tests/test_slice_backward.py                         | test_slice_backward_oob_end                                            |      1 |       0 |        1 |
| tests/test_slice_backward.py                         | test_slice_backward_oob_start                                          |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm                                                               |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_sparse_pattern                                                |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_uncoalesced_duplicate_indices                                 |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_explicit_zero_values                                          |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_non_contiguous_mat                                            |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_zero_sized                                                    |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_low_density                                                   |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_scales_with_nnz_not_dense_size                                |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_device_mismatch                                               |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_invalid_inputs                                                |      1 |       0 |        1 |
| tests/test_smm.py                                    | test_smm_edge_cases                                                    |      1 |       0 |        1 |
| tests/test_softshrink.py                             | test_softshrink                                                        |      1 |       0 |        1 |
| tests/test_softshrink.py                             | test_softshrink_out                                                    |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                    | test_bitwise_right_shift                                               |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                    | test_bitwise_right_shift_                                              |      1 |       0 |        1 |
| tests/test_special_bessel_j0.py                      | test_special_bessel_j0                                                 |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_large                                             |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_small_positive                                    |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_negative                                          |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_mid                                               |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln                                                   |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out                                               |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_edge_cases                                        |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py          | test_special_legendre_polynomial_p                                     |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py          | test_special_legendre_polynomial_p_various_n                           |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py             | test_special_modified_bessel_k0                                        |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py             | test_special_modified_bessel_k0_out                                    |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t                            |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t_scalar_n                   |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy                                                     |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy_                                                    |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy_tensor_scalar                                       |      1 |       0 |        1 |
| tests/test_special_xlogy.py                          | test_special_xlogy_scalar_tensor                                       |      1 |       0 |        1 |
| tests/test_squeeze_copy.py                           | test_squeeze_copy                                                      |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_tensor                                                 |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_scalar                                                 |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_tensor_                                                |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_scalar_                                                |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_scalar_tensor                                                 |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_scalar_scalar                                                 |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_complex                                               |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_float_tensor                                          |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_int_tensor                                            |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_int_scalar                                            |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p                                                             |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_                                                            |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_backward                                                    |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_backward_expanded_grad                                      |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_backward_special_values                                     |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_backward_matches_aten_rounding                              |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_backward_via_torch_dispatch                                 |      1 |       0 |        1 |
| tests/test_log1p.py                                  | test_log1p_backward_fused_kernel_count                                 |      1 |       0 |        1 |
| tests/test_tan.py                                    | test_tan                                                               |      1 |       0 |        1 |
| tests/test_tan.py                                    | test_tan_                                                              |      1 |       0 |        1 |
| tests/test_masked_scatter_backward.py                | test_accuracy_masked_scatter_backward_persistent                       |      0 |       1 |        1 |
| tests/test_nan_to_num.py                             | test_nan_to_num_hygon_special_values                                   |      0 |       1 |        1 |
| tests/test_nan_to_num.py                             | test_nan_to_num_hygon_storage_offset                                   |      0 |       1 |        1 |
| tests/test_nan_to_num.py                             | test_nan_to_num_hygon_fallback                                         |      0 |       1 |        1 |
| tests/test_nan_to_num.py                             | test_nan_to_num_hygon_scalar_delegates                                 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                             | test_nan_to_num_hygon_metadata_delegates                               |      0 |       1 |        1 |
| TOTAL                                                |                                                                        |    455 |       6 |      461 |
|                     filepath                     |                               function                               | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------ | -------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/ppu/test_gemm_runtime.py                   | tests/ppu/test_gemm_runtime.py                                       |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_dispatch                                  |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_enabled_flagtree_policy_propagates_contract_failures            |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_cost_model_failures_fuse_only_auto                              |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_auto_source_failure_warns_once_retries_and_recovers             |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure    |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_flagtree_proposer_cache_tracks_resolved_model_version           |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_hopper_mm_config_compiles_without_runtime_registration          |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_mul_config_compiles_and_binds_runtime_kernels                   |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                           | test_libcache_concurrent_write_on_signal                             |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update_functional.py  | test_batch_norm_with_update_functional_no_running_stats              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | test_grouped_gemm_w8a8                                               |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | test_grouped_gemm_w8a8_dtypes_tails                                  |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | test_grouped_gemm_w8a8_changing_expert_rows                          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                    |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes             |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                  |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows      |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                     |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail           |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation        |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                  | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                           | test_bmm_w8a8                                                        |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                           | test_bmm_w8a8_graph_replay                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                           | test_bmm_w8a8_einsum_graph_full_range                                |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                           | test_channel_int8_bmm_keyword_config                                 |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                           | test_channel_int8_bmm_input_contract                                 |      0 |      0 |       1 |        1 |
| tests/test_mhc_ops.py                            | test_hc_head_fused_kernel_vs_vllm                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_small_boundaries                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_integer_dtype_raises                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_complex_dtype_raises                           |      0 |      0 |       1 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_fp8                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_scale                                  |      0 |      0 |       1 |        1 |
| tests/test_thnn_fused_lstm_cell.py               | test_thnn_fused_lstm_cell                                            |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py               | test_thnn_fused_lstm_cell_with_bias                                  |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa                                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_uint8_and_layout                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_transposed_input                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_out                                       |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_vec                                       |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_vec_requires_one_size                     |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_logsumexp_backward_matches_aten_composite                       |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward_large_and_neg_inf                   |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward_empty_reduction                     |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_logsumexp_backward_no_grad_input                                |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp                                              |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_logsumexp_backward_high_rank_and_duplicate_dims                 |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                | test_triplet_margin_loss                                             |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                | test_triplet_margin_loss_p1_eps                                      |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                | test_triplet_margin_loss_extremal_p                                  |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                | test_triplet_margin_loss_empty_feature_dim                           |      1 |      0 |       0 |        1 |
| tests/test_triplet_margin_loss.py                | test_triplet_margin_loss_broadcast_and_promotion                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_uses_platform_appropriate_lock                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_flagtune_environment_controls_operator_selection                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_tuning_mode_environment_matrix                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_tuning_mode_defers_missing_package_handling_to_policy           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_flagtune_public_operator_selection                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_flagtune_registered_include_group                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_legacy_fallback_honors_operator_include                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_expanded_request_does_not_probe_platform_package                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_adapted_operator_rejects_invalid_cost_model_setting             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_disabled_flagtune_does_not_probe_platform_package               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_tuning_mode_rejects_non_binary_environment_values               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_adapted_libtuner_switches_default_expanded_and_cost_model       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libtuner_apply_defers_model_availability_to_policy              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_official_triton_libtuner_uses_unadapted_routes                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_decorator_cascade                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_pass_kernel_arg_via_kw                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_kernel_arg_apply_default                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_threadsafety                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_descriptor_cache_key_uses_resolved_type                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_descriptor_cache_key_without_descriptor_module                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_model_bundle_missing_error_supports_older_flagtree              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_key_without_vendor_hook                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_key_with_hygon_backend                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_key_normalizes_descriptor_arguments                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_run_normalizes_keyword_descriptors                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_key_orders_specialization_then_dns_then_constexpr      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_key_buckets_integers_by_triton_width                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_launch_options_key_selects_compile_options             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libentry_run_separates_compile_options                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_hash_generation                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_hash_changes_when_dependency_modified                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_official_triton_treats_model_annotation_as_unadapted            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_operator_fuse_invalidates_existing_dispatch_caches              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_legacy_fallback_prunes_and_restores_tuner_state                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_benchmark_success_count_tracks_finite_uncached_benchmarks       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_ordinary_libtuner_keeps_legacy_benchmark_arguments              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_cost_model_protocol_stays_explicit                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_replay_fallback_reuses_event_config_cache_namespace             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_config_cache_namespace_separates_replay_protocols               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_adapted_config_cache_namespace_separates_tuning_modes           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_benchmark_config_reuses_kernel_context_and_bypasses_caches      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_run_holds_tensor_arguments_weakly                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_benchmark_config_rejects_released_tensor_context                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                           | test_libcache_vllm_signal_scenario                                   |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                            | test_unique2                                                         |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                            | test_unique2_empty_input                                             |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                            | test_unique2_large_reduce                                            |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                            | test_unique2_edge_cases                                              |      1 |      0 |       0 |        1 |
| tests/test_unique2.py                            | test_unique2_float_special_values                                    |      1 |      0 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py | test_unsafe_masked_index_put_accumulate                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py             | test_upsample_bilinear2d_aa                                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py        | test_upsample_nearest1d_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py        | test_upsample_nearest1d_backward_with_scale                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py        | test_upsample_nearest1d_backward_empty                               |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py        | test_upsample_nearest1d_backward_uint8                               |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py        | test_upsample_nearest1d_backward_invalid_size                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py        | test_upsample_nearest1d_backward_grad_input                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py           | test_upsample_nearest_exact2d                                        |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py           | test_upsample_nearest_exact2d_out                                    |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy                                   |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_dtype_mapping                     |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_values                            |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_noncontiguous_batch               |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_transposed                        |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_high_rank_noncontiguous           |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_expanded                          |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_storage_offset                    |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_independent_storage               |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_empty                             |      1 |      0 |       0 |        1 |
| tests/test_view_as_complex_copy.py               | test_accuracy_view_as_complex_copy_error_paths                       |      1 |      0 |       0 |        1 |
| tests/test_weight_norm.py                        | test_weight_norm                                                     |      1 |      0 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_                                                          |      1 |      0 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_special_values_                                           |      1 |      0 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_tensor_scalar_                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                | test_bitwise_left_shift_                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                | test_bitwise_left_shift__shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                | test_bitwise_left_shift__ranges                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                | test_bitwise_left_shift__counts                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                | test_bitwise_left_shift__broadcast                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                | test_bitwise_left_shift__bools                                       |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                               | test_sinc                                                            |      1 |      0 |       0 |        1 |
| tests/test_sinc.py                               | test_sinc_                                                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim                                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_int_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_intlist_overload                                        |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_identity                                                |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_result_aliases_input                                    |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_non_contiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_empty_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_out_of_range                                            |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_destination_out_of_range                                |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_length_mismatch                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_repeated_axis                                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                            | test_movedim_0d_out_of_range                                         |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                           | test_argwhere                                                        |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                           | test_argwhere_edge_shapes                                            |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                           | test_argwhere_special_inputs                                         |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d                                                     |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_kernel_padding_stride                               |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_without_bias                                        |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_default_bias                                        |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_int_kernel_and_defaults                             |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_noncontiguous_input                                 |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_does_not_mutate_operands                            |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_rejects_unsupported_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_rejects_non_tensor_weight                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_rejects_rank3_weight                                |      1 |      0 |       0 |        1 |
| tests/test_thnn_conv2d.py                        | test_thnn_conv2d_rejects_cin_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                             | test_conv3d                                                          |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                             | test_conv3d_padding                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py     | test_nested_tensor_from_tensor_list                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py     | test_dispatch_reaches_gems_impl                                      |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                     | test_frobenius_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                     | test_frobenius_norm_zero_size                                        |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                     | test_frobenius_norm_duplicate_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors                                           |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_shapes                                    |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_int_bool                                  |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_zero_sized                                |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_element_order                             |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_non_contiguous                            |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_mixed_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_empty_list                                |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_single_non_contiguous                     |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_nan_inf                                   |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py              | test_flatten_dense_tensors_rejects_non_tensor_element                |      1 |      0 |       0 |        1 |
| tests/test_angle.py                              | test_angle                                                           |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                           | test_baddbmm_                                                        |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_values                                                      |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_tile_config                                                 |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_element_order                                               |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_strided_input                                               |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_mixed_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_invalid_rank                                                |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_unsupported_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_invalid_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                | test_ger_non_tensor_operand                                          |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                     | test_fw_primal_copy                                                  |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                     | test_fw_primal_copy_int                                              |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                     | test_fw_primal_copy_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                     | test_fw_primal_copy_out                                              |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                     | test_fw_primal_copy_high_rank                                        |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                     | test_fw_primal_copy_out_high_rank                                    |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                       | test_arange                                                          |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                       | test_arange_start_dtype_inference                                    |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                       | test_arange_start_float_args_follow_default_dtype                    |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                           | test_channel_int8_bmm                                                |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                           | test_channel_int8_bmm_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                           | test_bmm_w8a8_aligned                                                |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                           | test_bmm_w8a8_einsum_shapes                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                           | test_bmm_w8a8_rejects_non_int8                                       |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                           | test_channel_int8_bmm_output_arguments                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_basic                                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_with_range                                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_density                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_degenerate_range                                    |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                            | test_mhc_post_vs_ref                                                 |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                            | test_mhc_split_sinkhorn                                              |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                            | test_mhc_pre_vs_ref                                                  |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                            | test_mhc_bwd_vs_ref                                                  |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                            | test_hc_head_fused_kernel_vs_ref                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__basic                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__options                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__grad_scale                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__found_inf                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__empty                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__mixed_empty_and_nonempty                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__mismatched_list_lengths                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__mismatched_tensor_properties                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__later_entry_bad_dtype_or_device                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__later_entry_bad_state_step                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__multi_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__transposed_parity                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                     | test_fused_adagrad__internal_overlap_rejected                        |      1 |      0 |       0 |        1 |
| tests/test_lstm.py                               | test_lstm                                                            |      1 |      0 |       0 |        1 |
| tests/test_less_.py                              | test_less_                                                           |      1 |      0 |       0 |        1 |
| tests/test_less_.py                              | test_less_scalar_                                                    |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py             | test_wrapped_linear_prepack                                          |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py             | test_wrapped_linear_prepack_rounds_ties_to_even_and_clamps           |      1 |      0 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py             | test_wrapped_linear_prepack_rejects_invalid_shapes                   |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander                                                          |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_int64_large                                              |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_negative_values                                          |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_fp64                                                     |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_complex                                                  |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_zero_n                                                   |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_negative_n                                               |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_invalid_rank                                             |      1 |      0 |       0 |        1 |
| tests/test_vander.py                             | test_vander_output_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py     | test_upsample_lanczos2d_aa_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py     | test_upsample_lanczos2d_aa_backward_dtypes                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py     | test_upsample_lanczos2d_aa_backward_precomputed_path                 |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py     | test_upsample_lanczos2d_aa_backward_out                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py     | test_upsample_lanczos2d_aa_backward_noncontiguous_grad               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_ind2                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_ind1                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_non_spd                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_zero_diagonal_pivot                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_blocked_path                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_ind3                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_ind1_higher_dim                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_singular                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_out                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_non_positive_ind                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_invalid_input                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_non_spd_blocked_path                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_blocked_path_singular                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_input_not_mutated                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_out_overwrites_and_non_contiguous              |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_permutation_4x4                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                   | test_linalg_tensorinv_degenerate_leading_block                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_value_range                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_wide_values                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_accumulate_matches                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_stored_layout                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_hybrid_coo                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_strided_storage                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_special_values                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_out                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_out_stored_layout                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_dense_self                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_dense_mask                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_size_mismatch                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_sparse_dim_mismatch              |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_invalid_accumulate               |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_rejects_dense_out                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_mask_projection.py            | test_sparse_mask_projection_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_apply_rotary_pos_emb.py               | test_apply_rotary_pos_emb                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float                                                      |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_strided                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_integer_limits                                       |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_autograd                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_complex                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_negative_view                                        |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_cpu                                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                         | test_cast_Float_sparse                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                   | test_conv_depthwise2d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_dropout_pos_rejected                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_dropout_neg_degrades_to_zero           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_attn_bias_shapes                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_dual_dim_bias                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_onesided_cumseq_rejected               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_varlen_rejected                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py           | test_cudnn_attention_backward_value_head_dim                         |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                | test_cat                                                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                | test_cat_empty_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                | test_cat_out_matches_reference                                       |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                | test_cat_single_input_is_a_copy                                      |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                | test_cat_multi_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                             | test_dreglu                                                          |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized                              |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_axis                         |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_float_zero_points            |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_device_default_cpu           |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_memory_format                |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_requires_quantized_dtype     |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_rejects_bad_qparams          |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py | test_empty_per_channel_affine_quantized_rejects_string_memory_format |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                              | test_chalf_real                                                      |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                              | test_chalf_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_geqrf.py                              | test_geqrf                                                           |      1 |      0 |       0 |        1 |
| tests/test_geqrf.py                              | test_geqrf_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_geqrf.py                              | test_geqrf_return_structure                                          |      1 |      0 |       0 |        1 |
| tests/test_geqrf.py                              | test_geqrf_zero_and_tiny_sizes                                       |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_result_is_independent_of_input_storage                 |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_resizes_buffer                                     |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_writes_through_strided_buffer                      |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_reads_layout                                           |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_per_channel_quantization                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_extreme_qparams                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_storage_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_quantized_special_values                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_degenerate_shape                                       |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_degenerate_shape                                   |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_rejects_non_quantized_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_rejects_non_tensor_argument                            |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_rejects_mismatched_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py  | test_batch_norm_with_update_functional                               |      0 |      1 |       0 |        1 |
| TOTAL                                            |                                                                      |    315 |      1 |      36 |      352 |
