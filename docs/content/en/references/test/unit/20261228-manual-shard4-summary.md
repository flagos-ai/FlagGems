|                             filepath                             |                                             function                                              | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                              | test_override_call_count_snapshots_and_all_skip_restore                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_basic_override                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_multiple_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_restore_single_op                                                      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_restore_all                                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_context_manager                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_list_overrides                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_override_from_file                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_override_batch_from_files                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_override_nonexistent_file                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_override_missing_function                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_restore_without_override                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_operator_with_kwargs                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_concurrent_registries                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestDynamicOpOverride.test_override_special_ops                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestCLIOverride.test_parse_override_spec_colon                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestCLIOverride.test_parse_override_spec_equals                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestCLIOverride.test_parse_override_spec_invalid                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestCLIOverride.test_load_override_config_yaml                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestCLIOverride.test_load_override_config_json                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestCLIOverride.test_load_override_config_missing_file                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestIntegrationScenarios.test_ab_testing_scenario                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestIntegrationScenarios.test_progressive_override                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestPytestIntegration.test_override_option_registered                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestPytestIntegration.test_override_applied_through_cli                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestPytestIntegration.test_override_config_file_applied_through_cli                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestPytestIntegration.test_no_override_leaves_default_implementation                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestPytestIntegration.test_missing_operator_is_available_during_collection                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_kunlunxin_python_shim_override_only_for_cudnn_batch_norm |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_computes_requested_metrics_and_preserves_duplicate_shapes                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_reads_v2_rows_and_rounds_only_serialized_metrics                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_private_rows_map_platform_key_to_public_model_column                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_v3_requires_identical_benchmark_protocols                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_v3_protocol_is_preserved_in_comparison_output                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_rejects_ambiguous_or_incompatible_source_rows                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_keeps_invalid_measurements_but_omits_derived_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_cli_writes_baseline_and_ours_columns                                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_rejects_cross_platform_comparison                                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_comparison_requires_platform_identity                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                           | test_rejects_different_workload_dimension_schemas                                                 |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                  | test_addmm_activation                                                                             |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                  | test_addmm_activation_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp                                                                                |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out                                                                            |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_large_dynamic_range                                                            |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_mixed_infinities                                                               |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_nan_propagation                                                                |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_infinite_inputs                                                                |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_wide_dynamic_range_rows                                                        |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_fp64_precision                                                                 |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_complex                                                                        |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_complex_special_values                                                         |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_scalar                                                                         |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_scalar_invalid_dim                                                             |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_invalid_dim                                                                    |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_empty                                                                          |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out_empty                                                                      |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out_resizes                                                                    |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out_noncontiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out_rejects_mismatched_dtype                                                   |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out_rejects_mismatched_device                                                  |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_out_invalid_dim_does_not_touch_out                                             |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_noncontiguous_input                                                            |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_all_dims                                                                       |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_long_rows                                                                      |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_long_rows_special_values                                                       |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_long_row_fp64                                                                  |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_long_complex_rows                                                              |      1 |      0 |       0 |        1 |
| tests/test__logcumsumexp.py                                      | test__logcumsumexp_long_complex_rows_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data                                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_wide_support                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_out                                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_unsupported_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_invalid_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_incompatible_output                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_dense_inputs_rejected                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_data_dispatch                                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_negative_dim_entry_local                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test__sparse_softmax_backward_data_negative_dim_differs_from_pooled                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_parallel_paths                                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_small_duplicate_and_mismatched_support                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_small_coalesce_boundaries                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_gradient_support_larger_than_output                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_sparse_domain_duplicate_coalesce                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_dense_tail_tiled                                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_coalesce_fallback_dtypes                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_sparse_softmax_backward_uncoalesced_strided_values                                           |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                                     | test_gems_log_prefix                                                                              |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                                     | test_gems_log_logger                                                                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py                       | test_adaptive_avg_pool3d_backward_grad_input                                                      |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                          | test_add_relu__tensor                                                                             |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_beta_zero_ignores_bias                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_vector_bias_shapes                                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_scalar_bias                                                                            |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_padded_vector_bias                                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_out_beta_zero_ignores_bias                                                             |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_out_vector_bias_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_out_noncontiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_broadcast_bias                                                                         |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_dtype_fp32_accum                                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_dtype_beta_zero_ignores_bias                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_dtype_out_fp32_accum                                                                   |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_dtype_out_beta_zero_ignores_bias                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward_broadcast_bias                                                                |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward_single_input                                                                  |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward_fused_kernel_count                                                            |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                              | test_addmm_backward_fp64                                                                          |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator_backward.py                     | test_affine_grid_generator_backward_2d                                                            |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator_backward.py                     | test_affine_grid_generator_backward_3d                                                            |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_ties                                                                           |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_registered_dispatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_noncontiguous_and_nan                                                          |      1 |      0 |       0 |        1 |
| tests/test_amin.py                                               | test_amin_backward_single_kernel                                                                  |      1 |      0 |       0 |        1 |
| tests/test_apply_rotary_pos_emb.py                               | test_apply_rotary_pos_emb                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                            | test_arcsinh                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arcsinh.py                                            | test_arcsinh_out                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                                      | test_w4a8_g128_packer_rejects_invalid_contracts                                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_shapes                                                                        |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_layouts                                                                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_retain_and_accumulate                                                         |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_saved_input_version                                                           |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_no_grad                                                                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_half_rounding_boundary                                                        |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_float64                                                                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_double_backward_matches_native                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_no_torch_compute                                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_asinh_backward__leaf_error_preserves_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_inplace_saved_version_is_checked                                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_unary_plan_consumes_fresh_gradients_and_saved_hook_layout                                    |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_unary_plan_uses_current_stream_after_warmup                                                  |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_native_cuda_low_precision_rounding_regression                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_recursive_higher_derivatives_match_native                                                    |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                     | test_conjugate_imaginary_loss                                                                     |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__range                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__inplace_identity                                                                      |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__special_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__noncontiguous                                                                         |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                             | test_atanh__zero_size                                                                             |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward                                                                          |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_unbatched                                                                         |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_unbatched                                                                |      1 |      0 |       0 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_rejects_batched_grad_for_unbatched_input                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_reduce.py                         | test_accuracy_batch_norm_backward_reduce                                                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats                                                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                 | test_bitwise_and_scalar                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                 | test_bitwise_and_scalar_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                                  | test_bitwise_or_tensor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                                  | test_bitwise_or_tensor_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward                                                                          |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward_views_higher_order                                                       |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_block_diag_backward_views_one_input                                                          |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                | test_general_backward_first_order_only_contract                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_strided                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_fractional                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_requires_grad                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_complex                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_integer_limits                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                          | test_cast_Char_negative_view                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_graph_backward_matches_dispatched_input_arity                                            |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_backward_views_higher_order                                                              |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                       | test_cat_backward_views_one_input                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_out                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_abstract_never_launches                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_fake_backward_never_launches                                                            |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_real_tensors_keep_triton                                                                |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                               | test_ceil_registered_compile                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                                   | test_cholesky_inverse                                                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                                   | test_cholesky_inverse_upper                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                                   | test_cholesky_inverse_batch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp_preserves_wide_values                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                              | test_clamp_scalar_checks_finite_overflow                                                          |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip                                                                                |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_low_precision                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip__low_precision                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_value_ranges                                                                   |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip__value_ranges                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_value_ranges_byte                                                              |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_scalar_conversion                                                              |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_dtype_extremes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_nan_propagation                                                                |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_exception_column_stack                                                                       |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                       | test_column_stack_rejects_mismatched_rank                                                         |      1 |      0 |       0 |        1 |
| tests/test_conj_copy.py                                          | test_conj_copy                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_conj_copy.py                                          | test_conj_copy_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_conj_copy.py                                          | test_conj_copy_with_conj_bit                                                                      |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                             | test_conv3d                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                             | test_conv3d_padding                                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_supported                                                          |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_extended_parameters                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_groups_raise                                                        |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_arguments_raise                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_rejects_triplet_hyperparameters                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unsupported_dtype_raise                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unbatched_3d_matches_pytorch                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                                         |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_                                                                       |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_self_alias                                                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_dtype_conversion                                                       |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_nonempty_shrink_raises                                                 |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                             | test_copy_sparse_to_sparse_nonempty_grow                                                          |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                              | test_cosine_embedding_loss                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_1d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_1d_dilation                                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_2d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_large_kernel                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_2d_dilation                                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_2d_asymmetric                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_3d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_3d_dilation                                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_1d_asymmetric                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_3d_asymmetric                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_channel_counts_2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_channel_counts_1d_3d                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_pointwise_escape                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_scalar_params                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_output_shape                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_output_shape_grid                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_non_contiguous_input                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_non_contiguous_weight                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_interface                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_edge_cases                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                  | test_cudnn_convolution_invalid_ndim                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_of_bound                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_edge_coordinates                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_all_out_of_bound                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_accumulation                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_non_finite_grid                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_non_finite_grad_output                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_float64                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_empty                                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_invalid_inputs                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_resize                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_resize_warns                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_strided                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_out_dtype_mismatch                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                        | test_cudnn_grid_sampler_backward_dispatch                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_empty                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_out                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_operator_contract_cumsum_column_grid                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_operator_contract_cumsum_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_operator_contract_cumsum_empty_scalar_and_chunks                                             |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_view_rounding                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_scalar                                                                                |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_scalar_invalid_dim                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_out_scalar                                                                            |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_random                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_random_batch                                                                             |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_positive_definite                                                                        |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_negative_determinant                                                                     |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_diagonal                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_singular                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_empty                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_non_contiguous                                                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                | test_det_errors                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_backward.py                                  | test_diagonal_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_strided                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_strided_views                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_sparse_coo                                                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_sparse_compressed                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_nested                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_matches_reference_table                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_aliases_agree                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_is_dispatch_free                                                                         |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_dtype_and_device_independence                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_requires_grad_and_meta                                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_arg_validation                                                                           |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                                | test_dim_with_registration_active                                                                 |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_low_precision                                                                         |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_value_ranges                                                                          |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_low_precision_value_ranges                                                            |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_broadcast                                                                             |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_sentinel_divisors                                                                     |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_scalar_params                                                                         |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                             | test_divide_scalar_params_low_precision                                                           |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                          | test_dunder_or                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                          | test_dunder_or_scalar                                                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag                                                                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_forward_only                                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_bag                                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_index                                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_strided_weighted                                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mixed_indices_negative_padding                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_native_abi                                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_large_float64                                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_nonfinite_and_ties                                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_empty_table                                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_values                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_after_warmup                                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_metadata                                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default                                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_matches_embedding_bag                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_index_dtypes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_noncontiguous_inputs                                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                    | test_embedding_spmdm_validation                                                                   |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                              | test_equal                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_equal.py                                              | test_equal_integer_precision                                                                      |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_special_exp2                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py          | test_fake_quantize_learnable_per_tensor_affine                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py          | test_fake_quantize_learnable_per_tensor_affine_grad_factor                                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py | test_fake_quantize_per_tensor_affine_cachemask_backward_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn_complex32                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn_complex128                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                         | test_fft_irfftn_default_s                                                                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_dim_sweep                                                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_cpu_oracle                                                          |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_native_dropout                                                      |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_empty_gems_cpu_oracle                                               |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq                               |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_efficient_attention_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_efficient_attention_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_flash_attention_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_tensor_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_single_input_gradient                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_backward_grad_fn                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                                      | test_fmod_scalar_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py                            | test_large_foreach_reduction_on_device                                                            |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py                     | test_accuracy_fractional_max_pool3d_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_amsgrad_history                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_grad_scale                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                         | test_fused_adam_preserves_inputs_with_grad_scale                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm_no_weight                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm_aten_dispatch                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm_backward_multidim                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm_multidim_autograd                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                     | test_fused_rms_norm_backward_no_weight                                                            |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge_native_nondifferentiability                                                               |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge_scalar_rounding_no_grad                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge_wrapped_integer_scalar                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_ge_scalar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_comparisons_preserve_wide_values                                                             |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                 | test_comparison_common_dtype_differs_from_arithmetic_opmath                                       |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                                | test_glu                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                                | test_glu_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                                | test_glu_large_last_dim                                                                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_oh_ne_iw                                                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_nearest_half_integer                                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_dim_one_reflection                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_5d                                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_5d_varied_output                                                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_out_of_range_grid                                                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_empty_output                                                                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                                       | test_grid_sampler_error_paths                                                                     |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm.py                                         | test_grouped_mm                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                 | test_hadamard_transform                                                                           |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                 | test_hadamard_transform_mn                                                                        |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                 | test_hadamard_transform_mn_scale                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                 | test_hadamard_transform_mn_leading_dims                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_explicit                                                                            |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_explicit                                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_special_values                                                                      |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_special_values                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hinge_embedding_loss.py                               | test_hinge_embedding_loss                                                                         |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                             | test_accuracy_hstack                                                                              |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                             | test_exception_hstack                                                                             |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                 | test_i0                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                 | test_i0_                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                 | test_i0_out                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_i0.py                                                 | test_i0_backward                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift_int8                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift_range                                                                                |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift_broadcast_shift_counts                                                               |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift_broadcast                                                                            |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift_scalar_shift                                                                         |      1 |      0 |       0 |        1 |
| tests/test_ilshift.py                                            | test_ilshift_zero_count_range                                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_acc_false                                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_acc_true                                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__acc_false                                                                         |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__acc_true                                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_error_all_none                                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__error_all_none                                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_mixed_none_and_tensor                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__large_n_grid                                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__logical_grid_is_capped_and_stride_covers_all_tiles                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_mthreads_index_put__generated_kernel_widens_offsets_and_caps_grid                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__large_strided_offset                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__single_element_index                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_backward_single_grad_operand                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_row_backward_contract                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_boolean_coordinate_views                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_checked_broadcast                                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_short_joint_scalar_accumulate                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_duplicate_accumulate                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_accepts_expanded_input_without_mutation                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_overlap_guard_precedes_prepare                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_expanded_leading_bool_rows                                                         |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_boolean_normalized_once_public                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_disjoint_values_shared_storage_public                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__empty_selection_noop                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__negative_index_wraps                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put__half_accumulate_duplicates                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_mask_overwrite_partial_tile                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_mixed_index_gradients                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_negative_view                                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_zero_extent_prefix_mask                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_two_row_updates_preserve_precision_and_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_scalar_mask_overlap                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_nonleading_mask_gradient                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                          | test_index_put_broadcast_accumulation_workspace                                                   |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py            | test_infinitely_differentiable_gelu_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                         | test_ior_tensor                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                               | test_accuracy_isin                                                                                |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                               | test_accuracy_isin_scalar_tensor                                                                  |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                               | test_accuracy_isin_tensor_scalar                                                                  |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                     | test_jagged_to_padded_dense_forward                                                               |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                     | test_jagged_to_padded_dense_forward_padding                                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                | test_nondefault_stream                                                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                | test_empty_normalized_dimension                                                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                | test_strided_layer_norm_gradients                                                                 |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                               | test_leaky_relu_backward_                                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_uses_process_local_lock                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_replaces_inherited_lock                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_fork_child_first_calls_share_one_lock                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_flagtune_environment_controls_operator_selection                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_tuning_mode_environment_matrix                                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_tuning_mode_defers_missing_package_handling_to_policy                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_flagtune_public_operator_selection                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_flagtune_registered_include_group                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_legacy_fallback_honors_operator_include                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_expanded_request_does_not_probe_platform_package                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_adapted_operator_rejects_invalid_cost_model_setting                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_disabled_flagtune_does_not_probe_platform_package                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_tuning_mode_rejects_non_binary_environment_values                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_adapted_libtuner_switches_default_expanded_and_cost_model                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libtuner_apply_defers_model_availability_to_policy                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_official_triton_libtuner_uses_unadapted_routes                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_decorator_cascade                                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_pass_kernel_arg_via_kw                                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_kernel_arg_apply_default                                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_threadsafety                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_descriptor_cache_key_uses_resolved_type                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_descriptor_cache_key_without_descriptor_module                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_model_bundle_missing_error_supports_older_flagtree                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_key_without_vendor_hook                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_key_with_hygon_backend                                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_key_normalizes_descriptor_arguments                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_run_normalizes_keyword_descriptors                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_key_orders_specialization_then_dns_then_constexpr                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_key_buckets_integers_by_triton_width                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_launch_options_key_selects_compile_options                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libentry_run_separates_compile_options                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_hash_generation                                                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_hash_changes_when_dependency_modified                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_official_triton_treats_model_annotation_as_unadapted                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_operator_fuse_invalidates_existing_dispatch_caches                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_legacy_fallback_prunes_and_restores_tuner_state                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_strict_prune_rejects_illegal_launches                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_bench_treats_backend_compile_error_as_non_candidate                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_bench_still_raises_backend_compile_error_when_strict                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_strict_prune_cost_model_policy                                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_cost_model_retries_pruned_expanded_space                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_benchmark_success_count_tracks_finite_uncached_benchmarks                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_cost_model_protocol_stays_explicit                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_replay_fallback_reuses_event_config_cache_namespace                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_config_cache_namespace_separates_replay_protocols                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_adapted_config_cache_namespace_separates_tuning_modes                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_benchmark_config_reuses_kernel_context_and_bypasses_caches                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_run_holds_tensor_arguments_weakly                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_benchmark_config_rejects_released_tensor_context                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_libcache_vllm_signal_scenario                                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                           | test_tuner_releases_input_after_failure                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross_noncontiguous_input_and_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross_rejects_different_input_ranks                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross_conjugated_view                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                         | test_linalg_householder_product                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                         | test_linalg_householder_product_batched                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_gems_path_active                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_vector                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_matrix                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_batched                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_underdetermined                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_underdetermined_blocked                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_underdetermined_blocked_fp64                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_underdetermined_matrix                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_broadcast                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_tall_monolithic_edge                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_tall_blocked                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_tall_blocked_fp64                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_rank_deficient                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_near_singular                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_fp64                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_driver_rejected                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_degenerate                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_complex_fallback                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_square_wy                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_square_wy_fp64                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                                       | test_linalg_lstsq_underdetermined_wy                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                           | test_linalg_lu_solve_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                           | test_linalg_lu_solve_backward_lu_only                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                           | test_linalg_lu_solve_backward_b_only                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                           | test_linalg_lu_solve_backward_noncontiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                           | test_linalg_lu_solve_backward_forward_unchanged                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                           | test_linalg_lu_solve_backward_flags                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                       | test_linalg_matrix_sqrth_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                       | test_linalg_matrix_sqrth_backward_noncontiguous_lower_triangle                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                       | test_linalg_matrix_sqrth_backward_strided_grad_output                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                       | test_linalg_matrix_sqrth_backward_large_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                       | test_linalg_matrix_sqrth_backward_large_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py                       | test_linalg_matrix_sqrth_forward_keeps_inference_path                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward_partial                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward_noncontiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward_loss                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward_mode_r_raises                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward_complete_tall_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                                 | test_linalg_qr_backward_out_has_no_graph                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_empty                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_noncontiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_noncontiguous_multidim_lead                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_recovers_known_solution                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_dims                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_dims_defaults_to_none                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_dims_out_of_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_dims_duplicate                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_shape_mismatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_residual_is_small                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_singular_does_not_hang_or_crash                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_rejects_complex                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_fp64_preserved                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_fp64_accuracy_is_double_grade                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                 | test_linalg_tensorsolve_autograd_input_is_detached                                                |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_empty                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_int_promotes_to_float                                                                  |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                              | test_log10_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                                        | test_log_sigmoid                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_positive_definite                                                                     |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_batch                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4_nonfinite                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4_stable_lu                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4_pathological                                                     |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_negative_and_singular                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_tiny_nonzero_pivots                                                                   |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_noncontiguous_and_exported_api                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_empty                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_rejects_complex                                                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_rejects_autograd                                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_errors                                                                                |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                           | test_logspace                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_batch                                                                               |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_broadcast                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_non_contiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_out_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_dtype_mismatch                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_pivots_dtype                                                                        |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                | test_margin_ranking_loss                                                                          |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                | test_margin_ranking_loss_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                            | test_masked_softmax_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_negative                                                                        |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                                       | test_matrix_power_small_k                                                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                   | test_accuracy_max_pool3d_with_indices_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                   | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d                                   |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_range_sweep                                                                       |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_noncontiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_flat_width_limit                                                                  |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_oversized_flat                                                                    |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_oversized_flat_nan                                                                |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_oversized_flat_int64_extremes                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_even_count_picks_lower_middle                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_rejects_bad_out_dtype                                                             |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                         | test_median_out_rejects_cpu_out                                                                   |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm_backward.py                         | test_miopen_batch_norm_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar                                                                            |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_tensor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar                                                                            |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int                                                                        |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_int_float_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_bool                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_scalar_scalar_float                                                                      |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_tensor_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_tensor_scalar_inplace_tuning                                                             |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_broadcast_shape                                                                          |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_complex                                                                          |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_float_tensor                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_tensor                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_complex_int_scalar                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2                                  |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_basic                                                                           |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_broadcast                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_noncontiguous_and_selective                                                     |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_mixed_dtype                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_complex                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_registered_dispatch                                                             |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_backward_fused_kernel_count                                                              |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_noncontiguous_scalar_allocates_one_output                                                |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_runtime_layouts_and_strided_output                                                       |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                | test_mul_inplace_strided_broadcast_once                                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                     |      0 |      1 |       0 |        1 |
| tests/core/test_dynamic_override.py                              | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override          |      0 |      1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                   | test_report_conversion_requires_platform_identity                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_environment_snapshot_records_model_resolution_controls                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mul_shape_loader_aligns_optional_rhs_before_count                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mul_keeps_legacy_contract_dispatch                                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_route_platform_matches_default_manifest_catalog                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mm_executor_resolves_route_before_tuner_lookup                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_worker_routes_actual_tensors_once_before_binding                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_hopper_atomic_splitk_is_a_model_route                                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_operator_yaml_rejects_device_placement_policy                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_operator_yaml_rejects_arbitrary_invocation                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_shared_safe_references_cover_fields_shapes_and_invoke_args                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_shared_safe_references_reject_forward_dependencies_and_calls                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_operator_yaml_rejects_unknown_identity_namespace                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_public_operator_resolution_reports_missing_callable                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_load_new_shape_spec_with_optional_count                                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_load_legacy_shape_desc_without_count                                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_shape_validation_is_strict                                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_variant_resolution_follows_public_mm_priority                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mm_variant_filter_is_deferred_until_tensor_routing                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_mm_parent_percentage_limit_applies_to_raw_recipes                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_percentage_shape_limit_rejects_zero_resolved_shapes                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_max_shapes_parser_accepts_counts_and_percentages                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_max_shapes_parser_rejects_invalid_limits                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_count_sort_requires_count                                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_random_sort_is_reproducible                                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_cli_defaults_and_sort_parser                                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_merge_sqlite_shards_preserves_existing_rows                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_worker_success_and_failure_rows_use_platform_key                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_generic_scheduler_prepares_cases_from_operator_yaml                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_public_batch_api_returns_input_order_and_fail_fast_state                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                                   | test_sqlite_url_classification                                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py         | test_sparse_semi_structured_apply_kl3                                                             |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py         | test_sparse_semi_structured_apply_dispatch_kl3                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py         | test_sparse_semi_structured_apply_strided_kl3                                                     |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py         | test_sparse_semi_structured_apply_short_mask_kl3                                                  |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py         | test_sparse_semi_structured_apply_device_mismatch_kl3                                             |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                      | test_scaled_mm_v2                                                                                 |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                      | test_scaled_mm_v2_bias                                                                            |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                      | test_scaled_mm_v2_vs_torch                                                                        |      0 |      0 |       1 |        1 |
| tests/test__sparse_softmax_backward_data.py                      | test_matching_indices_strided_values                                                              |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_mthreads_specialized_beta_zero_ignores_bias                                            |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_large_matrix                                                                           |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_large_matrix_alpha_beta                                                                |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_small_square_large                                                                     |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_out_large_matrix                                                                       |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_bounded_workspace                                                                      |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_fallback_autotuning                                                                    |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_ascend_beta_cache_transitions                                                          |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_ascend_review_empty                                                                    |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_ascend_review_out_resize                                                               |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_ascend_review_beta_zero                                                                |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                              | test_addmm_ascend_review_out_validation                                                           |      0 |      0 |       1 |        1 |
| tests/test_amin.py                                               | test_amin_fp8_full_reduction                                                                      |      0 |      0 |       1 |        1 |
| tests/test_amin.py                                               | test_amin__fp8_full_reduction                                                                     |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                      | test_w4a8_g128_matches_reference                                                                  |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                      | test_w4a8_g128_decode_is_repeatable                                                               |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_poles_and_signed_zero                                                          |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_dynamic_view                                                                   |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_grid_stride                                                                    |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_reject_overlapping_writes                                                      |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_strided_launch_reuse                                                           |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_crossover                                                                      |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_strided_guards                                                                 |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__ascend_wave_boundary                                                                  |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__reject_before_mutation                                                                |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__reject_integer                                                                        |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__saved_values_and_negative_gradient                                                    |      0 |      0 |       1 |        1 |
| tests/test_atanh_.py                                             | test_atanh__saved_output_version                                                                  |      0 |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_ascend_strided_grad                                                      |      0 |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_default_stride                                                           |      0 |      0 |       1 |        1 |
| tests/test_avg_pool3d.py                                         | test_avg_pool3d_backward_aliased_operands                                                         |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats_empty                                                                       |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                   | test_bf16_stable_rows                                                                             |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                                   | test_torch_sort_stable_dispatches_bf16_rows                                                       |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_scalar_clamp_and_grad                                                            |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_scalar_clamp_inplace_alias                                                       |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_clamp_lone_nan_bound                                                             |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_fp64_tensor_clamp                                                                     |      0 |      0 |       1 |        1 |
| tests/test_clamp.py                                              | test_ascend_clamp_max_inplace_checks_finite_overflow                                              |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip_fp8                                                                            |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                               | test_accuracy_clip__fp8                                                                           |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward.py                        | test_convolution_double_backward                                                                  |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                     | test_accuracy_cslt_sparse_mm                                                                      |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                     | test_accuracy_cslt_sparse_mm_with_alpha                                                           |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                     | test_accuracy_cslt_sparse_mm_transpose                                                            |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_ascend_cumsum_widened_block_carry                                                            |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_ascend_cumsum_reuses_programs                                                                |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_mthreads_cumsum_dense_transpose_output_layout                                                |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_mthreads_cumsum_widened_loads                                                                |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_mthreads_functional_row_scan_dtype_and_strided_view                                          |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_ascend_explicit_dtype                                                                 |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_ascend_scalar                                                                         |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_cumsum_ascend_scalar_invalid_dim                                                             |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                             | test_kunlunxin_cumsum_dtype_layout_contract                                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_hygon_alignment                                                                |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_ascend_short_bags                                                              |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mthreads_launch                                                                |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_max                                                                   |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_masked_indices                                                        |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                               | test_special_exp2_large_fp32                                                                      |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                               | test_special_exp2_sdnn_boundary                                                                   |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_saved_state_arithmetic_range                                        |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_dynamic_broadcast_tail                                                                       |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_dynamic_mixed_stride                                                                         |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_special_values_and_wide_exponents                                                            |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_bounded_exponent_guard                                                                       |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_small_bounded_tiles                                                              |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_normal_and_exceptional_tiles                                                     |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_complex_broadcast                                                                            |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_broadcast_grad                                                                   |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_negative_view_grad                                                               |      0 |      0 |       1 |        1 |
| tests/test_float_power_tensor_tensor.py                          | test_float_power_gradient_across_double_overflow                                                  |      0 |      0 |       1 |        1 |
| tests/test_ge.py                                                 | test_ascend_fp64_tensor_comparisons_special_values                                                |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_index_put__bf16_strided_boundary                                                             |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_scalar_mask_inplace_preserves_storage                                                 |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_kunlun_index_put_ordered_duplicate_strided_slices                                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_kunlun_index_put_empty_slice_no_fast_launch                                                  |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_index_put_expanded_short_rows                                                                |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_index_put_expanded_short_row_autograd                                                        |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_index_put_half_accumulate_row_broadcast                                                      |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_kunlun_integer_bounds_preserve_legal_edges                                                   |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_complete_row_tail                                                           |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_narrow_owner_accumulate                                                     |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_narrow_owner_vjp                                                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_scalar_slices                                                               |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_scalar_slice_vjp                                                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_mask_accumulate                                                             |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_mask_accumulate_vjp                                                         |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_mixed_nonleading_slice                                                      |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_mixed_nonleading_slice_vjp                                                  |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_paired_overwrite                                                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_shared_coordinates                                                          |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_paired_overwrite_vjp                                                        |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_point_accumulate                                                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_point_accumulate_vjp                                                        |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_row_grid_limit                                                              |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                          | test_ascend_index_put_repeated_mixed_updates                                                      |      0 |      0 |       1 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py            | test_infinitely_differentiable_gelu_backward_int16                                                |      0 |      0 |       1 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py            | test_infinitely_differentiable_gelu_backward_broadcast                                            |      0 |      0 |       1 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py            | test_infinitely_differentiable_gelu_backward_large_grad                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm_backward.py                                | test_gcu300_backward_operand_layout                                                               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator                              |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_enabled_flagtree_policy_propagates_contract_failures                                         |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_cost_model_failures_fuse_only_auto                                                           |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_auto_source_failure_warns_once_retries_and_recovers                                          |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure                                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_flagtree_proposer_cache_tracks_resolved_model_version                                        |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_strict_prune_auto_missing_model_retries_legacy_space                                         |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_hopper_mm_config_compiles_without_runtime_registration                                       |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_mul_config_compiles_and_binds_runtime_kernels                                                |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                           | test_libcache_concurrent_write_on_signal                                                          |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                             | test_logdet_ascend_pivot_signs                                                                    |      0 |      0 |       1 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_large_order                                                                         |      0 |      0 |       1 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_out_large_order_non_contiguous                                                      |      0 |      0 |       1 |        1 |
| tests/test_lu_solve.py                                           | test_lu_solve_panel_ragged                                                                        |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                   | test_accuracy_max_pool3d_with_indices_backward_ascend_dispatch                                    |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                   | test_accuracy_max_pool3d_with_indices_backward_ascend_autograd                                    |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py                   | test_accuracy_max_pool3d_with_indices_backward_ascend_tails                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_mm_w8a8_int8                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_mm_w8a8_int8_strides                                                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_mm_w8a8_int8_updates                                                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_mm_w8a8_int8_empty                                                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_mm_w8a8_int8_reject_float                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_scaled_bias                                                                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_scaled_empty_bias                                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_scaled_graph_bias_updates                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_scaled_validation                                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_tensor_scales_without_bias                                                                   |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_scaled_unaligned_weight                                                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_prequantized                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_long_k_overflow                                                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_mixed_scales                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_graph_updates                                                                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                       | test_invalid                                                                                      |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_fp8                                                                                      |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_mthreads_fp8_overflow                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_fp8_                                                                                     |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_contiguous_alias_expanded                                                                |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar                                                                      |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_dtypes                                                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_large_tensor_scalar_inplace                                                              |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_meta_review                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_complex_grid_stride_review                                                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_broadcast_signed_zero                                                          |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_fp8_scalar_signed_zero                                                             |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_metax_e5m2_overflow_rounding                                                             |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_outer_broadcast_survives_int_only_next_power_of_2                                        |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_evas_mul_wide_integer                                                                        |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_small_numel_wide_storage_span                                                            |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_mul_wide_nd_stride_after_narrow_layout                                                       |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_hopper_head_mul                                                                              |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                | test_train_heads                                                                                  |      0 |      0 |       1 |        1 |
| TOTAL                                                            |                                                                                                   |    676 |      2 |     199 |      877 |
|                        filepath                         |                                 function                                  | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_mv.py                                        | test_mv                                                                   |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward                                                          |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_selective_gradient                                       |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_empty_matrix_vector_gradient_is_zero                     |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_single_kernel                                            |      1 |       0 |        1 |
| tests/test_mv.py                                        | test_mv_backward_undefined_gradcheck                                      |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_backward                                                             |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_dispatch_and_compute                                                 |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_saved_hooks_and_fresh_data                                           |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_nondefault_stream                                                    |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_overload_tie_gradient                                                |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                        | test_global_nanmedian_special_values                                      |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward_masks.py          | test_batch_norm_backward_stats_and_output_mask                            |      1 |       0 |        1 |
| tests/test_ne.py                                        | test_ne                                                                   |      1 |       0 |        1 |
| tests/test_ne.py                                        | test_ne_scalar                                                            |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py            | test_nested_tensor_from_tensor_list                                       |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py            | test_dispatch_reaches_gems_impl                                           |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_basic                                        |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_batch_sizes                                  |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_with_lengths                                 |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_minmax_seqlen                                |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_ragged_idx                                   |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                   | test_nested_view_from_jagged_int32_offsets                                |      1 |       0 |        1 |
| tests/test_nll_loss2d.py                                | test_nll_loss2d                                                           |      1 |       0 |        1 |
| tests/test_nll_loss2d.py                                | test_nll_loss2d_backward                                                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution                                           |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_kernel_size                               |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_padding_stride                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_default_stride                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_bias                                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_out                                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_noncontiguous                             |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_backward                                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_special_values                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_unsupported_dtype                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_input_shape                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_weight_shape                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_padding                          |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_stride                           |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_non_tensor_weight                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_nonsquare_kernel                          |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_                                                              |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_float_                                                  |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_tensor                                                  |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_float                                                  |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_honors_generator                                              |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_tensor                                                 |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm                                                         |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm_batch                                                   |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_accuracy_orgqr                                                       |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_k_cases                                                        |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_invalid_shapes                                                 |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_complex_is_explicitly_unsupported                              |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_accuracy_orgqr_out                                                   |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_out_multiple_noncontiguous_batch_dimensions                    |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_out_casts_only_final_result                                    |      1 |       0 |        1 |
| tests/test_orgqr.py                                     | test_orgqr_out_stride_alias_dtype_and_device_contract                     |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_constant                                                   |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_reflect                                                    |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_replicate                                                  |      1 |       0 |        1 |
| tests/test_pad_enum.py                                  | test__pad_enum_circular                                                   |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward                                                       |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward_p1                                                    |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward_pinf                                                  |      1 |       0 |        1 |
| tests/test_pdist_backward.py                            | test_pdist_backward_general                                               |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle                                                      |      1 |       0 |        1 |
| tests/test_pixel_unshuffle.py                           | test_pixel_unshuffle_out                                                  |      1 |       0 |        1 |
| tests/test_polar.py                                     | test_polar                                                                |      1 |       0 |        1 |
| tests/test_prelu.py                                     | test_prelu                                                                |      1 |       0 |        1 |
| tests/test_quantile.py                                  | test_quantile                                                             |      1 |       0 |        1 |
| tests/test_quantile.py                                  | test_quantile_dim                                                         |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d                                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out                                             |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_padding_neutral                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_all_padding_window                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_non_contiguous                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_storage_offset                              |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_resizes_and_adopts_quant_params             |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_is_input                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_rejects_mismatched_out                      |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_out_rejects_wrong_device                        |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_invalid_params                                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_invalid_shapes                                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_empty_batch                                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_non_contiguous_input                            |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_quant_params                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool1d.py                      | test_quantized_max_pool1d_unit_length                                     |      1 |       0 |        1 |
| tests/test_randn.py                                     | test_randn                                                                |      1 |       0 |        1 |
| tests/test_randn.py                                     | test_randn_large_output_offsets                                           |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_uses_flag_gems_view_path                                        |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_complex_view_semantics                                          |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_noncontiguous_complex_view                                      |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_non_complex_returns_input                                       |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_float8_returns_input                                            |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_autograd_view_relation                                          |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_view_version_tracking                                 |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_nonleaf_inplace_view_replay                           |      1 |       0 |        1 |
| tests/test_reglu.py                                     | test_reglu                                                                |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat                                                               |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_scalar_repeat_has_fresh_storage                                      |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward                                                      |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_leading_dims_round_between_sums                      |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_zero_repeat                                          |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_scalar_repeat_retains_backward_and_fresh_storage                     |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy                                          |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_noncontiguous_input                      |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_storage_offset                           |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_independent_storage                      |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_zero_dim                                 |      1 |       0 |        1 |
| tests/test_resolve_conj.py                              | test_resolve_conj                                                         |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell                                               |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_non_contiguous                                |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_zero_sized                                    |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_invalid_input                                 |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_complex_rejected                              |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_autograd_graph                                |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_keyword_arguments                             |      1 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu                                                                |      1 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu_                                                               |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_runtime_tuple_keys_preserve_nested_abi_without_values                |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive                   |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_include_dtype_and_alignment                        |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_pointwise_schema_preserves_explicit_constexpr_arguments              |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps                            |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_all_negative_logits        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_weights_match_output       |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_forward                                               |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_backward                                              |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_lengths                                               |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_offsets                                               |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_lengths                                      |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_lengths_out                                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_offsets_out                                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_lengths_out                                  |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_offsets_out                                  |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_backward_offsets                                      |      1 |       0 |        1 |
| tests/test_segment_reduce.py                            | test_segment_reduce_indices_unsupported                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_c_contiguous_stride_normal                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_c_contiguous_stride_with_zero_size                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_f_contiguous_stride_normal                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_f_contiguous_stride_with_zero_size                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_ordered_stride_normal                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_ordered_stride_with_zero_size                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_stride_order                                                         |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_shape_empty                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_shape1                                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_shape2                                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_stride_empty                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_stride1                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_the_same_stride2                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_c_contiguous_empty                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_all_c_contiguous1                                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_heuristics_for_tile_size                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_heuristics_for_num_warps                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_contiguous                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_transposed_is_not_viewable                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_keeps_transposed_layout                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_unit_dims_any_stride                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_scalar_and_empty                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                               | test_compute_stride_matches_torch_view                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_vjp                                                                  |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_registered_forward_backward                                          |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_pointwise_autograd                                                   |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_fresh_gradients                                             |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_current_stream_and_hooks                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_saved_tensor_hook_layout                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_sin_supplied_gradient                                                |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_prepared_rejects_incompatible_gradient_metadata                      |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_native_low_precision_cos_rounding                                    |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_recursive_higher_derivatives_match_native                            |      1 |       0 |        1 |
| tests/test_sin_backward.py                              | test_mixed_layout_rounding                                                |      1 |       0 |        1 |
| tests/test_slice_scatter.py                             | test_slice_scatter                                                        |      1 |       0 |        1 |
| tests/test_slice_scatter.py                             | testslice_scatter_with_self_overlapping_input                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d_backward.py              | test_slow_conv_dilated3d_backward                                         |      1 |       0 |        1 |
| tests/test_sobol_engine_initialize_state_.py            | test_sobol_engine_initialize_state_                                       |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_sort                                                                 |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_packed_merge_reuses_int64_index_buffer                               |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_sort_stable                                                          |      1 |       0 |        1 |
| tests/test_sort.py                                      | test_sort_stable_odd_hiddensize                                           |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_explicit_size                                      |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_infer_size                                         |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_blocksize                                          |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                         | test_sparse_bsr_tensor_rejects_wrong_layout                               |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_explicit_size                                      |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_infer_size                                         |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_infer_size_trailing_empty_rows                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_aliases_values                                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_rejects_dtype_mismatch                             |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                         | test_sparse_csc_tensor_roundtrip_to_csr                                   |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward                                                 |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward_needs_input_grad                                |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_backward_uncoalesced_sparse_self                         |      1 |       0 |        1 |
| tests/test_sparse_mask_backward.py                      | test_sparse_mask_dispatch_gradient                                        |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py              | test_sparse_semi_structured_addmm                                         |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py              | test_sparse_semi_structured_addmm_with_alpha_beta                         |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai                                                      |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_small_int                                            |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_out                                                  |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_out_small_int                                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_v.py            | test_special_chebyshev_polynomial_v                                       |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_v.py            | test_special_chebyshev_polynomial_v_small_int                             |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv                                                       |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_out                                                   |      1 |       0 |        1 |
| tests/test_special_erfinv.py                            | test_special_erfinv_                                                      |      1 |       0 |        1 |
| tests/test_special_i0e.py                               | test_special_i0e                                                          |      1 |       0 |        1 |
| tests/test_special_i0e.py                               | test_special_i0e_out                                                      |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                          | test_special_log_ndtr                                                     |      1 |       0 |        1 |
| tests/test_special_ndtr.py                              | test_special_ndtr                                                         |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v                               |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v_scalar_n                      |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor           |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py    | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar           |      1 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy                                                        |      1 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy_                                                       |      1 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy_tensor_scalar                                          |      1 |       0 |        1 |
| tests/test_special_xlogy.py                             | test_special_xlogy_scalar_tensor                                          |      1 |       0 |        1 |
| tests/test_square.py                                    | test_square                                                               |      1 |       0 |        1 |
| tests/test_square.py                                    | test_square_                                                              |      1 |       0 |        1 |
| tests/test_square.py                                    | test_square_out                                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma                                                       |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_statistics                                            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_randomness                                            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_tiny_alpha                                            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_generator_reproducible                                |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_rejects_non_floating                                  |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_rejects_float64                                       |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_generator_advances_state                              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_native_autograd_contract                              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward                                              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_enters_custom_function                       |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_noncontiguous_and_expanded_grad              |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_small_alpha_taylor_branch                    |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_large_alpha                                  |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_empty_and_scalar                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_needs_input_grad                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_matches_fused_grad                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                            | test_standard_gamma_backward_first_order_only                             |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward                                                         |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_alpha                                                   |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_needs_input_grad                                        |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_real_scalar                                             |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_complex_tensor_tensor                                   |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_complex_scalar                                          |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_complex_conjugate_semantics                             |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_registered_dispatch                                     |      1 |       0 |        1 |
| tests/test_sub_backward.py                              | test_sub_backward_cpu_isolation_while_enabled                             |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims                                                             |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_negative_dims                                               |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_scalar_and_empty                                            |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_storage_offset_preserved                                    |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_shares_storage                                              |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_autograd                                                    |      1 |       0 |        1 |
| tests/test_swapdims.py                                  | test_swapdims_invalid_dims                                                |      1 |       0 |        1 |
| tests/test_tan.py                                       | test_tan                                                                  |      1 |       0 |        1 |
| tests/test_tan.py                                       | test_tan_                                                                 |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward                               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_optional_grads                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_noncontiguous                 |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_empty                         |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_special_values                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_is_differentiable             |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_invalid_shape                 |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py    | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit  |      1 |       0 |        1 |
| tests/test_threshold_backward_.py                       | test_threshold_backward_                                                  |      1 |       0 |        1 |
| tests/test_topk_backward.py                             | test_topk_backward                                                        |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz                                                                |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_edge_cases                                                     |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_large_reduction                                                |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_empty_input                                                    |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_single_length_dim                                              |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_invalid_dim                                                    |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_non_contiguous                                                 |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_int_promotion                                                  |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_fp64                                                           |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_complex                                                        |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_bool                                                           |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_invalid_dx                                                     |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_empty_dim_ordering                                             |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_single_length_dim_ordering                                     |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_bool_complex_ordering                                          |      1 |       0 |        1 |
| tests/test_trapz.py                                     | test_trapz_backward                                                       |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                        | test_patch_missing_nearbyint_uses_rint                                    |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw                                |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw_with_offset                    |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw_edge_cases                     |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw_large                          |      1 |       0 |        1 |
| tests/test_unique2.py                                   | test_unique2                                                              |      1 |       0 |        1 |
| tests/test_unique2.py                                   | test_unique2_empty_input                                                  |      1 |       0 |        1 |
| tests/test_unique2.py                                   | test_unique2_large_reduce                                                 |      1 |       0 |        1 |
| tests/test_unique2.py                                   | test_unique2_edge_cases                                                   |      1 |       0 |        1 |
| tests/test_unique2.py                                   | test_unique2_float_special_values                                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index.py                       | test_unsafe_masked_index                                                  |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                       | test_upsample_bilinear2d                                                  |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward                                          |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_with_scale                               |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_half_scale                               |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_empty                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_uint8                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_invalid_size                             |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_grad_input                               |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py         | test_upsample_nearest_exact2d_backward                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py         | test_upsample_nearest_exact2d_backward_with_scales                        |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args                               |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_invalid_indices               |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_invalid_metadata              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride          |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride  |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_dispatch                      |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_zero_compressed_axis          |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_zero_axis_metadata            |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices     |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py    | test_validate_sparse_compressed_tensor_args_large_batch                   |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander                                                               |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_non_contiguous                                                |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_int                                                           |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_int64_large                                                   |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_negative_values                                               |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_fp64                                                          |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_complex                                                       |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_zero_n                                                        |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_negative_n                                                    |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_invalid_rank                                                  |      1 |       0 |        1 |
| tests/test_vander.py                                    | test_vander_output_dtype                                                  |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_fresh_tensor                                                 |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_bumps_on_inplace_ops                                         |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_inplace_under_no_grad                                        |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_views_share_base_counter                                     |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_noncontiguous_and_strided_views                              |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_dtype_sweep                                                  |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_sparse_layouts                                               |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_inference_mode_raises                                        |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_meta_tensor                                                  |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_matches_reference_table                                      |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_dispatch_sentinel_composite_key                              |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_disjoint_from_native_neighbors                               |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_non_tensor_input                                             |      1 |       0 |        1 |
| tests/test_version.py                                   | test_version_bump_sequence_matches_native                                 |      1 |       0 |        1 |
| tests/test_weight_norm.py                               | test_weight_norm                                                          |      1 |       0 |        1 |
| tests/test_xlogy_.py                                    | test_xlogy_                                                               |      1 |       0 |        1 |
| tests/test_xlogy_.py                                    | test_xlogy_special_values_                                                |      1 |       0 |        1 |
| tests/test_xlogy_.py                                    | test_xlogy_tensor_scalar_                                                 |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_kunlun_repeat_backward_launch_entry                                  |      0 |       1 |        1 |
| tests/test_repeat.py                                    | test_thead_scalar_repeat_integer_count                                    |      0 |       1 |        1 |
| tests/test_repeat.py                                    | test_iluvatar_repeat_high_rank                                            |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare         |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_kunlunxin_flash_negative_tail                                        |      0 |       1 |        1 |
| tests/test_sin_backward.py                              | test_backward_input_device_guard                                          |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_scalar                                                          |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_empty                                                           |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_invalid_dim                                                     |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_singleton_does_not_alias_input                                  |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_singleton_noncontiguous_input                                   |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_rejects_oversized_logical_extent                                |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_preserves_signed_zero_bits                                      |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero               |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_sort_nan_ordering_is_path_independent                                |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_hygon_radix32_preserves_nan_and_signed_zero                          |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_metax_radix_preserves_nan_and_signed_zero                            |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_metax_dense_int64_merge_large_row_ties                               |      0 |       1 |        1 |
| tests/test_sort.py                                      | test_hygon_long_wide_int64_key_path                                       |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_rejects_fp8                                          |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                           | test_special_airy_ai_out_rejects_fp8                                      |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_v.py            | test_special_chebyshev_polynomial_v_rejects_fp8                           |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_wide_window                              |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py               | test_upsample_nearest1d_backward_scale_gap                                |      0 |       1 |        1 |
| TOTAL                                                   |                                                                           |    358 |      24 |      382 |
