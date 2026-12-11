|                         filepath                         |                                           function                                            | passed | failed | skipped | SUBTOTAL |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                      | test_override_call_count_snapshots_and_all_skip_restore                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_basic_override                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_multiple_overrides                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_restore_single_op                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_restore_all                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_context_manager                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_list_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_override_from_file                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_override_batch_from_files                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_override_nonexistent_file                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_override_missing_function                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_restore_without_override                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_operator_with_kwargs                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_concurrent_registries                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestDynamicOpOverride.test_override_special_ops                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestCLIOverride.test_parse_override_spec_colon                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestCLIOverride.test_parse_override_spec_equals                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestCLIOverride.test_parse_override_spec_invalid                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestCLIOverride.test_load_override_config_yaml                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestCLIOverride.test_load_override_config_json                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestCLIOverride.test_load_override_config_missing_file                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestIntegrationScenarios.test_ab_testing_scenario                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestIntegrationScenarios.test_progressive_override                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestPytestIntegration.test_override_option_registered                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestPytestIntegration.test_override_applied_through_cli                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestPytestIntegration.test_override_config_file_applied_through_cli                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestPytestIntegration.test_no_override_leaves_default_implementation                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestPytestIntegration.test_missing_operator_is_available_during_collection                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                      | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_computes_requested_metrics_and_preserves_duplicate_shapes                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_reads_v2_rows_and_rounds_only_serialized_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_private_rows_map_platform_key_to_public_model_column                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_v3_requires_identical_benchmark_protocols                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_v3_protocol_is_preserved_in_comparison_output                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_rejects_ambiguous_or_incompatible_source_rows                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_keeps_invalid_measurements_but_omits_derived_metrics                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_cli_writes_baseline_and_ours_columns                                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_rejects_cross_platform_comparison                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_comparison_requires_platform_identity                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                   | test_rejects_different_workload_dimension_schemas                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d                                                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_public                                                               |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_4d_input                                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_dispatch_kernels                                                     |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_out_4d_input                                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_public_out_overload                                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_public_out_overload_4d_input                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                       | test_adaptive_avg_pool3d_public_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test__list_to_tensor.py                            | test_accuracy__list_to_tensor                                                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16                                                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_extreme_values                                                  |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_boundary                                                        |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                   | test__saturate_weight_to_fp16_nan                                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_default_form                                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_dtype_conversion                                                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_dtype_conversion_float64                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_int_overload_keeps_input_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_hybrid                                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_backward_hybrid                                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_backward_all_single                                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_special_values                                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_special_values_dtype_conversion                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_dtype_in_default_form                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_half_to_float                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_out_of_range_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_zero_dim_input                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_dense_input                                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                            | test_sparse_softmax_dispatch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                   | test_absolute__non_contiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d_backward.py               | test_adaptive_avg_pool2d_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                                   | test_add_relu                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addcmul_.py                                   | test_addcmul_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py                      | test_affine_grid_generator                                                                    |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_ties                                                                       |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_registered_dispatch                                                        |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_noncontiguous_and_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_amax.py                                       | test_amax_backward_single_kernel                                                              |      1 |      0 |       0 |        1 |
| tests/test_any.py                                        | test_any                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_any.py                                        | test_any_dims                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_any.py                                        | test_any_dim                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_out_integer_rejects                                                               |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_boundaries_and_out_of_domain                                                      |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_empty_and_scalar                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_range                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_special_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_noncontiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_zero_size                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin__range                                                                            |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin__inplace_identity                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin__noncontiguous                                                                    |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin__zero_size                                                                        |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_out_range                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_out_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                                     | test_arcsin_out_zero_size                                                                     |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                   | test_argwhere                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                   | test_argwhere_edge_shapes                                                                     |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                   | test_argwhere_special_inputs                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_out_integer_rejects                                                                |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_range                                                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_integer                                                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_all_integer                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_boundary_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_noncontiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_zero_size                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_out_range                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_out_noncontiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                                      | test_atan2_out_zero_size                                                                      |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward_dispatch.py                    | test_backward_real_dispatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward_dispatch.py                    | test_backward_uses_gems_compute                                                               |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward_dispatch.py                    | test_inplace_saved_version_is_checked                                                         |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                         | test_non_nvidia_heuristic_import_failure_does_not_fallback                                    |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                         | test_mthreads_softmax_non_inner_uses_mthreads_heuristic                                       |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                           | test_batch_norm_elemt                                                                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update                                                                   |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update_non_contiguous_params                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update_requires_running_stats                                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update_param_size_mismatch                                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update_empty_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py           | test_binary_cross_entropy_with_logits                                                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py           | test_binary_cross_entropy_with_logits_mean                                                    |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py           | test_binary_cross_entropy_with_logits_sum                                                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py           | test_binary_cross_entropy_with_logits_weight                                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py           | test_binary_cross_entropy_with_logits_pos_weight                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                        | test_bitwise_left_shift_                                                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                        | test_bitwise_left_shift__shapes                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                        | test_bitwise_left_shift__ranges                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                        | test_bitwise_left_shift__counts                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                        | test_bitwise_left_shift__broadcast                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                        | test_bitwise_left_shift__bools                                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                  | test_bitwise_xor_scalar_tensor                                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                  | test_bitwise_xor_scalar_tensor_extremes                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                  | test_bitwise_xor_scalar_tensor_bounds                                                         |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                   | test_can_cast_category_boundaries                                                             |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                   | test_can_cast_full_dtype_grid                                                                 |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                   | test_can_cast_registered_on_composite_key                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                  | test_cast_Long                                                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                  | test_cast_Long_strided                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_zero_distance                                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_padded_lanes_no_nan                                                       |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_p_zero                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cdist_backward.py                             | test_cdist_backward_partial_zero_diff                                                         |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle.py                            | test_channel_shuffle                                                                          |      1 |      0 |       0 |        1 |
| tests/test_chunk_cat.py                                  | test_chunk_cat_1d                                                                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_cat.py                                  | test_chunk_cat_2d_dim0                                                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_cat.py                                  | test_chunk_cat_2d_dim1                                                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_cat.py                                  | test_chunk_cat_multiple_tensors                                                               |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_preserve_format_layout                                                             |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_non_contiguous_values                                                              |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_autograd                                                                           |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_autograd_non_contiguous                                                            |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                      | test_clone_under_torch_compile                                                                |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations                                                                             |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_int_bool                                                                    |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_row_order                                                                   |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_nan_inf                                                                     |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_default_arguments                                                           |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_rejects_negative_r                                                          |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                               | test_combinations_rejects_non_1d                                                              |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                            | test_constant_pad_nd                                                                          |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                            | test_constant_pad_nd_non_contiguous                                                           |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                            | test_constant_pad_nd_zero_value                                                               |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                            | test_constant_pad_nd_partial_dims                                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                           | test_conv_depthwise3d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                 | test_convert_weight_to_int4pack                                                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_inplace_same_dtype                                                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_singleton_nonunit_stride                                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_inplace_broadcast                                                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_inplace_dtype_fallback                                                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_inplace_float8_e8m0fnu                                                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_inplace_float8_e8m0fnu_to_float32                                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_inplace_mixed_dtype_triton                                                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_functional_same_dtype                                                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                       | test_copy_functional_broadcast                                                                |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_special_values                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_empty                                                                               |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_even_property                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cosh.py                                       | test_cosh_noncontiguous                                                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices                                                                             |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_bsr                                                                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_batched                                                                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_int32_buffer                                                                |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_alias_and_mutation                                                          |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_dispatch_stability                                                          |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_dispatch_sentinel                                                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                               | test_crow_indices_unsupported_layout_raises                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_layout                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fp64_inference_variance                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_adversarial                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_invalid                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_autograd_after_registration                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_singleton                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_empty                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_parameter_shape                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fused_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_invalid                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_registered                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_singleton_stride                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_inference_placeholders                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_fast_path_boundaries                                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm.py                           | test_cudnn_batch_norm_out_fast_path                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_non_contiguous                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_nan_inf_grid                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_special_values                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_invalid_grid                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_out                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_out_resize                                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_out_strided                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                         | test_cudnn_grid_sampler_out_dtype_mismatch                                                    |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_dtype                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_low_precision_multitile                                                          |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace                                                                          |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_long_row_int16                                                           |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_low_precision_multitile                                                  |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_non_contiguous                                                           |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_non_contiguous_tile_boundary                                             |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_dtype_mismatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_inplace_bool_unsupported                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                    | test_cumprod_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_dequantize.py                                 | test_dequantize                                                                               |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_int_bool                                                                        |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_element_order                                                                   |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_transposed                                                                      |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_nan_inf                                                                         |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_default_offset                                                                  |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_backward_sum                                                                    |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_backward_non_contiguous_grad                                                    |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_backward_complex_sum                                                            |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_large_output_is_deterministic                                                   |      1 |      0 |       0 |        1 |
| tests/test_diagflat.py                                   | test_diagflat_rejects_non_int_offset                                                          |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_strided                                                                              |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_strided_views                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_sparse_coo                                                                           |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_sparse_compressed                                                                    |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_nested                                                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_matches_reference_table                                                              |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_aliases_agree                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_is_dispatch_free                                                                     |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_dtype_and_device_independence                                                        |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_requires_grad_and_meta                                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_arg_validation                                                                       |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                        | test_dim_with_registration_active                                                             |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                     | test_divide_low_precision                                                                     |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                  | test_dunder_or                                                                                |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                  | test_dunder_or_scalar                                                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag                                                                            |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_forward_only                                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_single_bag                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_single_index                                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_strided_weighted                                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_mixed_indices_negative_padding                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_native_abi                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_large_float64                                                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_nonfinite_and_ties                                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_empty_table                                                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_invalid_values                                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_invalid_after_warmup                                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_invalid_metadata                                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_default                                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_default_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_matches_reference                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_noncontiguous_inputs                                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_validation                                                          |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                        | test_special_erf                                                                              |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                        | test_erf                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                        | test_erf_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                | test_exponential                                                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                | test_exponential_moments                                                                      |      1 |      0 |       0 |        1 |
| tests/test_exponential.py                                | test_exponential_far_left_tail                                                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask                                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even                         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_out                                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty                                |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout                                                                          |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_no_train                                                                 |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_p_zero                                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_p_one                                                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                            | test_feature_dropout_inplace                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                        | test_fix                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                        | test_fix_byte                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_accuracy_flipud                                                                          |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_accuracy_flipud_non_float                                                                |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_accuracy_flipud_low_precision                                                            |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_accuracy_flipud_complex                                                                  |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_accuracy_flipud_autograd                                                                 |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_accuracy_flipud_noncontiguous                                                            |      1 |      0 |       0 |        1 |
| tests/test_flipud.py                                     | test_flipud_rejects_zero_dimensional_input                                                    |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor                                                                              |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_byte                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar                                                                              |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_tensor_inplace                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_inplace                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_byte                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_inplace_byte                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_value_ranges                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_params                                                                       |      1 |      0 |       0 |        1 |
| tests/test_fmod.py                                       | test_fmod_scalar_broadcast                                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                | test_sign_special_values                                                                      |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_special_values                                                            |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_expanded_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_dispatch_registration                                                     |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                      | test_frexp_backward_float64_unsupported                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw__tensor_lr                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_amp                                                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_mixed_state                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_channels_last                                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_many_tensors                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_empty                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_invalid                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_invalid_hyperparameter                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_dispatch                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_native                                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_optimizer                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_graph                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_launch_boundaries                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_bias_correction                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_invalid_lr_dtype                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_bulk_validation                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_storage_offsets                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__multitensor                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__grad_scale                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__found_inf                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__tensor_lr                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__rejects_mixed_dtype_list                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__rejects_grad_dtype_mismatch                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__single_launch                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__heterogeneous_batch_accuracy                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__cuda_graph_capture                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__cuda_graph_capture_amp                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__cuda_graph_capture_tensor_lr                                                  |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__tensor                                                                               |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__scalar                                                                               |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__backward_other                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__backward_view                                                                        |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__scalar_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__backward_rejects_leaf                                                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__scalar_backward_rejects_leaf                                                         |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__aliased_operand                                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__view_receiver                                                                        |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__invalid_operand                                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                        | test_ge__unsupported_dtype                                                                    |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                           | test_glu_backward_jvp                                                                         |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                           | test_glu_backward_jvp_broadcast_dgrad                                                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                            | test_grid_sampler_2d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                            | test_grid_sampler_2d_oh_ne_iw                                                                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                            | test_grid_sampler_2d_nearest_half_integer                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                            | test_grid_sampler_2d_dim_one_reflection                                                       |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                        | test_grouped_mm_backward_functional                                                           |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                        | test_grouped_mm_backward_autograd                                                             |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                        | test_grouped_mm_backward_matches_autograd_grad                                                |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                        | test_grouped_mm_backward_non_contiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                        | test_grouped_mm_backward_3d_uniform                                                           |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                             | test_hamming_window                                                                           |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                             | test_hamming_window_periodic                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                             | test_hamming_window_periodic_alpha                                                            |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                             | test_hamming_window_periodic_alpha_beta                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                  | test_hardtanh_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                  | test_hardtanh__explicit                                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                  | test_hardtanh__special_values                                                                 |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                      | test_accuracy_histc                                                                           |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                      | test_accuracy_histc_with_range                                                                |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_boundary_x_zero                                                                  |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_boundary_a_one                                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_boundary_large_x                                                                 |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_extreme_asym                                                                     |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_extreme_asym_large                                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_inf_nan                                                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_extreme_ratios                                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_large_a_small_x                                                                  |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_series_cf_boundary                                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_asym_threshold                                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_large_a_moderate_x                                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                    | test_igammac_log_uniform                                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                | test_index_copy                                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                | test_index_copy_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                | test_index_copy_int32_dim0_views                                                              |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_hybrid                                                                           |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_empty                                                                            |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_alias_and_mutation                                                               |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_uncoalesced_rejected                                                             |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_unsupported_layout_raises                                                        |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_dense_rejected                                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices_uncoalesced_keeps_coordinates                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices_empty                                                                           |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices_hybrid                                                                          |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices_alias_and_mutation                                                              |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices_unsupported_layout_raises                                                       |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test__indices_dense_rejected                                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices.py                                    | test_indices_backward_non_differentiable                                                      |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_batch                                                                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_requires_pivoting                                                                |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_identity_product                                                                 |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_noncontiguous                                                                    |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_empty                                                                            |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                    | test_inverse_unsupported_dtype                                                                |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                    | test_isclose                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                      | test_istft_roundtrip                                                                          |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                      | test_istft_1d_signal                                                                          |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                      | test_istft_variants                                                                           |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                      | test_istft_center_false                                                                       |      1 |      0 |       0 |        1 |
| tests/test_istft.py                                      | test_istft_errors                                                                             |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                    | test_l1_loss                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                    | test_l1_loss_int_reduction                                                                    |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                    | test_l1_loss_broadcast                                                                        |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                    | test_l1_loss_empty                                                                            |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                    | test_l1_loss_functional                                                                       |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                    | test_l1_loss_invalid_reduction                                                                |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                 | test_leaky_relu                                                                               |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                 | test_leaky_relu_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                 | test_leaky_relu_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu.py                                 | test_leaky_relu_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_uses_platform_appropriate_lock                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_environment_controls_operator_selection                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_environment_matrix                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_defers_missing_package_handling_to_policy                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_public_operator_selection                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_registered_include_group                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_legacy_fallback_honors_operator_include                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_expanded_request_does_not_probe_platform_package                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_operator_rejects_invalid_cost_model_setting                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_disabled_flagtune_does_not_probe_platform_package                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_rejects_non_binary_environment_values                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_libtuner_switches_default_expanded_and_cost_model                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libtuner_apply_defers_model_availability_to_policy                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_official_triton_libtuner_uses_unadapted_routes                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_decorator_cascade                                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_pass_kernel_arg_via_kw                                                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_kernel_arg_apply_default                                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_threadsafety                                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_descriptor_cache_key_uses_resolved_type                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_descriptor_cache_key_without_descriptor_module                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_model_bundle_missing_error_supports_older_flagtree                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_without_vendor_hook                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_with_hygon_backend                                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_normalizes_descriptor_arguments                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_run_normalizes_keyword_descriptors                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_orders_specialization_then_dns_then_constexpr                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_buckets_integers_by_triton_width                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_launch_options_key_selects_compile_options                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_run_separates_compile_options                                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_hash_generation                                                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_hash_changes_when_dependency_modified                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_official_triton_treats_model_annotation_as_unadapted                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_operator_fuse_invalidates_existing_dispatch_caches                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_legacy_fallback_prunes_and_restores_tuner_state                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_rejects_illegal_launches                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_cost_model_policy                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_cost_model_retries_pruned_expanded_space                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_success_count_tracks_finite_uncached_benchmarks                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_cost_model_protocol_stays_explicit                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_replay_fallback_reuses_event_config_cache_namespace                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_config_cache_namespace_separates_replay_protocols                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_config_cache_namespace_separates_tuning_modes                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_config_reuses_kernel_context_and_bypasses_caches                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_run_holds_tensor_arguments_weakly                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_config_rejects_released_tensor_context                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libcache_vllm_signal_scenario                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_random                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_random_batch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_positive_definite                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_negative_determinant                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_diagonal                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_singular                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_empty                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_non_contiguous                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_errors                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_out_errors                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_single_element                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_noncontiguous                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_uses_autograd_function                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_requires_grad_mode                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                     | test_linalg_inv_ex_backward_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_random_input                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_rectangular_batched                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_pivot_modes                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_matches_rule                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_forward_unchanged                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex_backward.py               | test_linalg_lu_factor_ex_backward_check_errors                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                        | test_linalg_matrix_sqrth                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                        | test_linalg_matrix_sqrth_noncontiguous_and_lower_triangle                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                        | test_linalg_matrix_sqrth_invalid_input                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                        | test_linalg_matrix_sqrth_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                        | test_linalg_matrix_sqrth_out_resize                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test_linalg_solve_ex                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test_linalg_solve_ex_batched                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_batched                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_left_false                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_vector_rhs                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_broadcast_batches                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_row_pivoting                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_singular                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_complex                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_non_contiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_dtype_mismatch                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_ex.py                            | test__linalg_solve_ex_aux_outputs_usable                                                      |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_2d_with_bias                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_2d_without_bias                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_3d_with_bias                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_1d_with_bias                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                     | test_linear_bias_cancellation                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                 | test_log_normal                                                                               |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                 | test_log_normal_params                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                 | test_log_normal_moments                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                 | test_log_normal_moments_large_std                                                             |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                 | test_log_normal_large_shapes                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp                                                                             |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_autograd_chain                                                     |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_non_contiguous                                                     |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_negative_and_middle_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_wide_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_zero_length                                                        |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_scalar_input                                                       |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                               | test_logcumsumexp_backward_use_gems_entry                                                     |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                             | test_logit_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                             | test_logit_backward_eps                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_batch                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_broadcast                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_out_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_dtype_mismatch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                   | test_lu_solve_pivots_dtype                                                                    |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                        | test_margin_ranking_loss                                                                      |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                        | test_margin_ranking_loss_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                    | test_masked_softmax_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_propagates_nan                                                                       |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_uncontiguous                                                                         |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_dim                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_dim_big_shape                                                                        |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_full_reduction                                                              |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_full_reduction_ties                                                         |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_dim                                                                         |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_dim_ties                                                                    |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_dim_nan                                                                     |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_full_reduction_nan                                                          |      1 |      0 |       0 |        1 |
| tests/test_max.py                                        | test_max_backward_autograd_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_max_unpool3d.py                               | test_max_unpool3d                                                                             |      1 |      0 |       0 |        1 |
| tests/test_max_unpool3d.py                               | test_max_unpool3d_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                        | test_mixed_dtypes_linear                                                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_int_dtype                                                                       |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_intlist_overload                                                                |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_identity                                                                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_result_aliases_input                                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_non_contiguous_input                                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_empty_tensor                                                                    |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_autograd                                                                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_out_of_range                                                                    |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_destination_out_of_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_length_mismatch                                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_repeated_axis                                                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_0d_out_of_range                                                                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_formula_matches_aten_cpu                                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_strided_grad_output                                      |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_odd_class_count                                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_hinge_uses_input_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_target_patterns                                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_class_count                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_extra_reduction_values                                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_empty_batch                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_scalar_grad_output                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_half_dtypes                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_invalid_target_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_invalid_is_target_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_invalid_target_shape                                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py            | test_multilabel_margin_loss_backward_invalid_reduction                                        |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                 | test_nan_to_num                                                                               |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                | test_narrow_copy                                                                              |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                | test_narrow_copy_negative_start                                                               |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                | test_narrow_copy_full_slice                                                                   |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                | test_narrow_copy_1d                                                                           |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention                                                              |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention_self_attention                                               |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention_no_weights                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention_no_average                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention_src_mask                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention_key_padding_mask                                             |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                | test_native_multi_head_attention_generic_mask                                                 |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                  | test_negative_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py       | test_nested_tensor_from_mask_left_aligned                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py       | test_nested_tensor_from_mask_left_aligned_edge                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py               | test_nested_view_from_buffer_copy                                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py               | test_nested_view_from_buffer_copy_oversized_tail                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_zero_boundary                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_nan                                                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_inf                                                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_finfo_extremes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_scalar_y                                                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_scalar_x                                                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_scalar_nan_y                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_scalar_inf_y                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                 | test_nextafter_rejects_expanding_self_                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_pretune.py                           | test_report_conversion_requires_platform_identity                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_environment_snapshot_records_model_resolution_controls                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mul_shape_loader_aligns_optional_rhs_before_count                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mul_keeps_legacy_contract_dispatch                                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_route_platform_matches_default_manifest_catalog                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mm_executor_resolves_route_before_tuner_lookup                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_worker_routes_actual_tensors_once_before_binding                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_hopper_atomic_splitk_is_a_model_route                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_operator_yaml_rejects_device_placement_policy                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_operator_yaml_rejects_arbitrary_invocation                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_shared_safe_references_cover_fields_shapes_and_invoke_args                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_shared_safe_references_reject_forward_dependencies_and_calls                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_operator_yaml_rejects_unknown_identity_namespace                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_public_operator_resolution_reports_missing_callable                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_load_new_shape_spec_with_optional_count                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_load_legacy_shape_desc_without_count                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_shape_validation_is_strict                                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_variant_resolution_follows_public_mm_priority                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mm_variant_filter_is_deferred_until_tensor_routing                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_mm_parent_percentage_limit_applies_to_raw_recipes                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_percentage_shape_limit_rejects_zero_resolved_shapes                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_max_shapes_parser_accepts_counts_and_percentages                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_max_shapes_parser_rejects_invalid_limits                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_count_sort_requires_count                                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_random_sort_is_reproducible                                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_cli_defaults_and_sort_parser                                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_merge_sqlite_shards_preserves_existing_rows                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_worker_success_and_failure_rows_use_platform_key                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_generic_scheduler_prepares_cases_from_operator_yaml                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_public_batch_api_returns_input_order_and_fail_fast_state                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                           | test_sqlite_url_classification                                                                |      0 |      0 |       1 |        1 |
| tests/test__sparse_softmax.py                            | test__sparse_softmax_rejects_fp8_in_default_form                                              |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_functional_float8                                                                   |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_contiguous_boundaries_exact                                                         |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_empty_exact                                                                         |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_noncontiguous_source_exact                                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_noncontiguous_destination_exact                                                     |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_dtype_conversion_matches_cpu                                                        |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_broadcast_sources_exact                                                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_unaligned_storage_offset_exact                                                      |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_preserves_special_values_exact                                                      |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_across_devices_exact                                                                |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_across_devices_is_refused_when_re_entered                                           |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_identical_alias_is_a_no_op                                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_functional_shapes_exact                                                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_functional_strided_template_exact                                                   |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_functional_cross_dtype_exact                                                        |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_splits_when_wider_than_pointwise_can_index                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_flat_grid_never_exceeds_core_dim                                                         |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_capped_grid_covers_every_tile                                                       |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_flat_kernel_offset_widths_agree                                                          |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_real_large_input_exact                                                              |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_ascend_review_lazy_bits                                                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_ascend_review_overlap                                                               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_ascend_review_lazy_same_storage                                                     |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                       | test_copy_ascend_review_component_capped_offsets                                              |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_hygon_alignment                                                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_ascend_short_bags                                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_mthreads_launch                                                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_iluvatar_max                                                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                              | test_embedding_bag_iluvatar_masked_indices                                                    |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                               | test_fused_adamw_alignment_classes                                                            |      0 |      0 |       1 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__rejects_mixed_device_list                                                     |      0 |      0 |       1 |        1 |
| tests/test_fused_sgd_.py                                 | test_fused_sgd__launches_on_param_device                                                      |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                  | test_hardtanh__unsupported_dtype                                                              |      0 |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py            | test_hygon_remainder_signed_divisors                                                          |      0 |      0 |       1 |        1 |
| tests/test_igammac.py                                    | test_igammac_composed_baseline_matches_torch                                                  |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator                          |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_enabled_flagtree_policy_propagates_contract_failures                                     |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_cost_model_failures_fuse_only_auto                                                       |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_auto_source_failure_warns_once_retries_and_recovers                                      |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure                             |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_flagtree_proposer_cache_tracks_resolved_model_version                                    |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_auto_missing_model_retries_legacy_space                                     |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_hopper_mm_config_compiles_without_runtime_registration                                   |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_mul_config_compiles_and_binds_runtime_kernels                                            |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_libcache_concurrent_write_on_signal                                                      |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_nonvector_bias                                                                    |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_nonvector_bias_graph                                                              |      0 |      0 |       1 |        1 |
| tests/test_linear.py                                     | test_linear_nonvector_bias_cancellation                                                       |      0 |      0 |       1 |        1 |
| tests/test_max.py                                        | test_max_all_neg_inf                                                                          |      0 |      0 |       1 |        1 |
| tests/test_max.py                                        | test_max_int                                                                                  |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py               | test_index_put_large_paged_stride_and_graph                                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py               | test_index_put_transposed_and_accumulate                                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                 | test_nan_to_num_hygon_special_values                                                          |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                 | test_nan_to_num_hygon_storage_offset                                                          |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                 | test_nan_to_num_hygon_fallback                                                                |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                 | test_nan_to_num_hygon_scalar_delegates                                                        |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                 | test_nan_to_num_hygon_metadata_delegates                                                      |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update_backward                                                          |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                                               |    660 |      1 |      96 |      757 |
|                        filepath                         |                              function                               | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution                                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_kernel_size                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_padding_stride                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_default_stride                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_bias                                |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_out                                 |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_noncontiguous                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_backward                            |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_special_values                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_unsupported_dtype                   |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_input_shape                 |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_weight_shape                |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_padding                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_stride                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_non_tensor_weight                   |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_nonsquare_kernel                    |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_                                                        |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_float_                                            |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_tensor                                            |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_float                                            |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_honors_generator                                        |      1 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_tensor                                           |      1 |       0 |        1 |
| tests/test_one_hot.py                                   | test_one_hot                                                        |      1 |       0 |        1 |
| tests/test_one_hot.py                                   | test_one_hot_inference_mode                                         |      1 |       0 |        1 |
| tests/test_outplace_fused_experts.py                    | test_outplace_fused_experts_accuracy                                |      1 |       0 |        1 |
| tests/test_outplace_fused_experts.py                    | test_outplace_fused_experts_does_not_modify_input                   |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_accuracy                                     |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_broadcast                                    |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_ndim3plus                                    |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_broadcast_ndim3plus                          |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_fp64                                         |      1 |       0 |        1 |
| tests/test_pin_memory.py                                | test_pin_memory                                                     |      1 |       0 |        1 |
| tests/test_pin_memory.py                                | test_pin_memory_registered_on_composite_key                         |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss                                      |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss_broadcast_noncontiguous              |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss_empty                                |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_accuracy_poisson_nll_loss_boundary                             |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_mixed_dtype_promotion                         |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_mixed_dtype_exceptions                        |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_bool_input_nonlog_rejected                    |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_complex                                       |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_complex_target_full_rejected                  |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_invalid_broadcast                             |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_special_eps                                   |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                          | test_poisson_nll_loss_reduction_boundary                            |      1 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                     | test_prelu_kernel_backward                                          |      1 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                     | test_prelu_kernel_backward_per_channel                              |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm                                           |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_channels_last                             |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_empty                                     |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_zero_output_scale                         |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_bad_size                                  |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_bad_dtype                                 |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out                                       |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out_mismatched_qparams                    |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out_resizes                               |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out_storage_offset                        |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out_empty                                 |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out_wrong_dtype                           |      1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                      | test_quantized_batch_norm_out_wrong_device                          |      1 |       0 |        1 |
| tests/test_rand_like.py                                 | test_rand_like                                                      |      1 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py                 | test_reflection_pad3d_backward                                      |      1 |       0 |        1 |
| tests/test_renorm_.py                                   | test_renorm_                                                        |      1 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                | test_replication_pad3d_backward                                     |      1 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                | test_replication_pad3d_backward_rejects_mismatched_leading_shape    |      1 |       0 |        1 |
| tests/test_resize_output.py                             | test_resize_output                                                  |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                  | test_rnn_tanh_forward_modes                                         |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                  | test_rnn_tanh_comprehensive_forward_shapes                          |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                  | test_rnn_tanh_large_hidden                                          |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                  | test_rnn_tanh_dropout_one                                           |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                  | test_rnn_tanh_data                                                  |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                                  | test_rnn_tanh_data_dispatch                                         |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                             | test_rowwise_prune                                                  |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                             | test_rowwise_prune_all_kept                                         |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                             | test_rowwise_prune_none_kept                                        |      1 |       0 |        1 |
| tests/test_rsub.py                                      | test_rsub_tensor                                                    |      1 |       0 |        1 |
| tests/test_rsub.py                                      | test_rsub_scalar                                                    |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_all_negative_logits  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_weights_match_output |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_forward                                         |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_backward                                        |      1 |       0 |        1 |
| tests/test_select_scatter.py                            | test_select_scatter                                                 |      1 |       0 |        1 |
| tests/test_select_scatter.py                            | test_select_scatter_with_self_overlapping_input                     |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_vjp                                                            |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_always_zero                                               |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_registered_forward_backward                                    |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_pointwise_autograd                                             |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_fresh_gradients                                       |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_current_stream_and_hooks                              |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_saved_tensor_hook_layout                              |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_gradient_is_independent_and_writable                      |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_backward_does_not_retain_input_values                     |      1 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward                                                 |      1 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward_oob_end                                         |      1 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward_oob_start                                       |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d                                            |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_geometry                                   |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_int_vs_triple_args                         |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_unbatched_input                            |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_non_contiguous                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_out                                        |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_out_unbatched                              |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_empty_output                               |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_empty_batch                                |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_zero_in_channels                           |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_invalid_arguments                          |      1 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py                 | test_soft_margin_loss_backward                                      |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm                                                   |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_broadcast                                         |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out                                               |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_noncontiguous                                     |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_rejects_shape_mismatch                            |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_dense_mat1_fallback                               |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_dense_mat1_uses_gems_addmm                        |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out_resize                                        |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_dispatch_reaches_gems_impl                                     |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out_dense_mat1                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_out_overload_dispatch_reaches_gems_impl                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_explicit_size                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_infer_size                            |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_rejects_bad_layout                    |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap    |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum                                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_keeps_layout_not_values                         |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_explicit_zeros                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_empty_input                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_dtype                                           |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_unsorted_columns                                |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_out                                             |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_rejects_bad_request                             |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__identity                                        |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__sparse_dims_grow                                |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__hybrid_sparse_dims_grow                         |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow                                 |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow_complex                         |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__empty_reinterpret                               |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__non_empty_rejects                               |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__rejects_non_coo                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_empty                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_uncoalesced                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype                                               |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim                                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_all                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_dtype                                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_negative                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_keeps_structural_zeros                          |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_hybrid_dense_dims                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_input                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_zero_size_dims                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_integer_promotion                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_duplicate_dim_raises                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_out_of_range_dim_raises                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dense_input_raises                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_csr_input_raises                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out_dtype_mismatch_raises                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype_accumulator_precision                         |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_complex                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_reaches_gems_impl                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_covers_every_overload                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_matches_aten                            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u                                 |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u_tensor_n                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u_guard_scalar                    |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u_guard_tensor                    |      1 |       0 |        1 |
| tests/test_special_expit.py                             | test_special_expit                                                  |      1 |       0 |        1 |
| tests/test_special_i1.py                                | test_special_i1                                                     |      1 |       0 |        1 |
| tests/test_special_i1.py                                | test_special_i1_out                                                 |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp                                              |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_multi_dim                                    |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_single_element                               |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_large_values                                 |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_negative_large_values                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_all_negative_inf                             |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_zeros                                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_extreme_mixed                                |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round                                                  |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_out                                              |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_midpoints                                        |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_decimals                                         |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_out_decimals                                     |      1 |       0 |        1 |
| tests/test_special_softmax.py                           | test_special_softmax                                                |      1 |       0 |        1 |
| tests/test_special_softmax.py                           | test_special_softmax_with_dtype                                     |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_config_round_trip                                              |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_benchmark_round_trip                                           |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_reload_existing_db_via_automap                                 |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_blob_mode_round_trip                                           |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum                                                            |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum_dim                                                        |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum_dim_out                                                    |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum_out                                                        |      1 |       0 |        1 |
| tests/test_sym_size.py                                  | test_sym_size                                                       |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot                                                      |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_out                                                  |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_invalid_dims                                         |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_dtype_device_validation                              |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_out_contract                                         |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_unsupported_dtypes                                   |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_backward                                             |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward_impl.py        | test_thnn_fused_lstm_cell_backward_impl                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices                                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices                                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_default_options                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_default_options                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_sparse_int64_extremes                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_sparse_int64_extremes                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_far_offset_fast_paths                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_far_offset_fast_paths                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_int32_emitted_value_boundary                      |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_int32_emitted_value_boundary                      |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_unrepresentable_int32_value               |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_unrepresentable_int32_value               |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_invalid_arguments                                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_invalid_arguments                                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_size_overflow                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_size_overflow                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_allocation_size_overflow                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_allocation_size_overflow                  |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc                                                          |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_                                                         |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_special_values                                           |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_always_rounds_towards_zero                               |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_integer_input                                            |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_small_int_input                                          |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_empty                                                    |      1 |       0 |        1 |
| tests/test_uniform_.py                                  | test_uniform_                                                       |      1 |       0 |        1 |
| tests/test_unsafe_masked_index.py                       | test_unsafe_masked_index                                            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py           | test_upsample_bilinear2d_aa_backward                                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input                         |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_contiguous              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_channels_last_tiles                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_strided_tiles                      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_cpu_legacy_reference               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_native_device_scales               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_scale_contract                     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_scale_contract          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_resize                  |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_mismatch                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_invalid                            |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_requires_positive_scales           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_deterministic                      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_accumulates_fp32                   |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_preserves_fp64                     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_uint8                              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_int64_address                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_uint8                        |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_noncontiguous                |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_grad_input                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args                                |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args_invalid_indices                |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args_invalid_metadata               |      1 |       0 |        1 |
| tests/test_vdot.py                                      | test_vdot                                                           |      1 |       0 |        1 |
| tests/test_weight_int4pack_mm_with_scales_and_zeros.py  | test_weight_int4pack_mm_with_scales_and_zeros                       |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy                                                          |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_out                                                      |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_special_values                                           |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_tensor_scalar_out                                        |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_scalar_tensor                                            |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_scalar_tensor_out                                        |      1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_gate_engages                                     |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_gate_defers                                      |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_gate_limits_follow_element_width                 |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax                                                  |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_out                                              |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_half_to_float                                    |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_neg_inf                                          |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_at_row_cap                                       |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_non_contiguous                                   |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare   |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_kunlunxin_flash_negative_tail                                  |      0 |       1 |        1 |
| tests/test_sign_backward.py                             | test_backward_input_device_guard                                    |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py         | test_stage_deepseek_v4_mega_moe_inputs_accuracy                     |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py         | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size      |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_full_reduction_fp16_partial_overflow                   |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_large_ascend_reduction_tile                                |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_ascend_grid_stride                                         |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_launch_grid_limit                                          |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_empty_output_does_not_launch                           |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_real_core_dim_limit                                    |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_forced_grid_stride                                     |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_grid_stride_noncontiguous_dtype                        |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_broadcast_gradient_core_dim                            |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_full_reduction_forced_grid_stride                          |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_empty_review                                           |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_empty_review                                               |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_out_noncontiguous_review                                   |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_partial_precision_review                                   |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_bool_counts_true                                       |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_narrow_int_accumulates_in_int64                        |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_out_preserves_strided_buffer                           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8_grouped_scale_nvidia                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8_row_scale                                       |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_edges                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_all_encodings                                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_empty                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_strides_graph_and_ties                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_validation                                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_partition_tails                                       |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_single_group_scales                                   |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_ascend                                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_edges_ascend                                          |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_maximum_row_ascend                                    |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_all_finite_encodings_ascend                           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_graph_replay_changed_inputs_ascend                    |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend               |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_unaligned_storage_and_current_stream_ascend           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_large_k_ascend                                        |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_over_sort_capacity_ascend                             |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_output_dtype_and_strides_ascend                       |      0 |       1 |        1 |
| tests/test_trunc.py                                     | test_trunc_float8_byte_path                                         |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_iluvatar_rejects_fp64              |      0 |       1 |        1 |
| TOTAL                                                   |                                                                     |    266 |      53 |      319 |
