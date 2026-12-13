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
| tests/test_hypot.py                                      | test_hypot                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                      | test_hypot_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                   | test_special_gammaincc                                                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                   | test_igammac_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_scalar                                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_scalar_                                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_tensor_value                                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_duplicate_index                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_large_row_fill                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_grid_stride                                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy                                                                             |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_empty                                                                       |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy                                                                            |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_empty                                                                      |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out                                                                        |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out_noncontiguous_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_noncoo_layout_raises_not_implemented                                       |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                 | test_ior_scalar                                                                               |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                   | test_isfinite                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor_scalar                                                                              |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm                                                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm                                                                               |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_fp32_affine                                                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_statistics                                                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_statistics_dtype_matches_aten                                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_large_m                                                              |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_output_mask                                                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_from_forward                                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_fp32_statistics                                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_nvidia_paths                                                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_fp32_affine_noncontiguous                                                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_empty_rows                                                                    |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                       | test_lerp                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                       | test_lerp_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                       | test_lerp_scalar                                                                              |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                       | test_lerp_scalar_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                       | test_lerp_tensor_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                       | test_lerp_scalar_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_generic_and_cached_binding_agree                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_current_tensors_and_unspecialized_values_are_not_frozen                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_defaults_and_explicit_keyword_values_share_correct_plan                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_unspecialized_integer_width_matches_generic                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cached_binding_preserves_backend_tensor_specialization                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_custom_constexpr_uses_generic_fallback                                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_hooks_receive_current_arguments                                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_replaced_kernel_cache_entry_refreshes_launch_constants                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_launch_plan_does_not_retain_input_tensors                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_offline_benchmark_clear_also_releases_launch_plans                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cached_binding_requires_explicit_opt_in                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_unsupported_triton_uses_generic_binding                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_disabled_binding_does_not_enter_fast_path                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cold_launch_uses_generic_path                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cached_binding_preserves_custom_specialization_key                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_binding_plans_are_scoped_to_device                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_mode_change_clears_cached_binding_plans                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                 | test_linalg_eig                                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                 | test_linalg_eig_batched                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                       | test_linalg_ldl_factor_ex                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_random                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_random_batch                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_large_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_tiny_norm                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_multitile_a6                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_nan                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_batch_consistency                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_diagonal                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_zero                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_one_by_one                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_non_contiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_errors                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_out                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                          | test_linalg_matrix_exp_out_errors                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_public_api                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_noncontiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_empty                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_rank_deficient                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_invalid_input                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_out_noncontiguous_buffers                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind2                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind1                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_spd                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_zero_diagonal_pivot                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_blocked_path                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind3                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_ind1_higher_dim                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_singular                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_positive_ind                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_invalid_input                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_contiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_non_spd_blocked_path                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_blocked_path_singular                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_input_not_mutated                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_out_overwrites_and_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_permutation_4x4                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_degenerate_leading_block                                                |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_empty                                                                              |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_noncontiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_int_promotes_to_float                                                              |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_backward_expanded_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                      | test_log10_backward_special_values                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                        | test_log_sigmoid_forward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                        | test_log_sigmoid_forward_known_values                                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                 | test_logical_or                                                                               |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                 | test_logical_or_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_lstm.py                                       | test_lstm                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_noncontiguous                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_shares_storage                                                                        |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_autograd                                                                              |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                         | test_mT_rank1_raises                                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter_backward.py                    | test_accuracy_masked_scatter_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_strided_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_conjugate_state                                                                 |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_write_through                                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_0d_scalar                                                                       |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_registered_dispatch_preserves_lazy_conj_and_backward                            |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_special_values                                                                  |      1 |      0 |       0 |        1 |
| tests/test_matrix_H.py                                   | test_matrix_H_rejects_non_matrix                                                              |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d.py                                 | test_max_pool3d                                                                               |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d.py                                 | test_max_pool3d_autograd                                                                      |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim                                                                               |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_keepdim_shapes                                                                |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_ties                                                                          |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_strided_nonlast_reduction                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_even_count_picks_lower_middle                                                 |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_propagates_nan                                                                |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_scalar_input                                                                  |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_empty_reduction_dim_raises                                                    |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_empty_but_nonzero_reduction                                                   |      1 |      0 |       0 |        1 |
| tests/test_median_dim.py                                 | test_median_dim_named_dim_preserves_names                                                     |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_single_side                                                             |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_ties                                                                    |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_nan                                                                     |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_signed_zero                                                             |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_broadcast                                                               |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_non_contiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_direct_entry                                                            |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_zero_numel                                                              |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort_preserves_nan_payloads                                                             |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort_out_alias_across_sort_paths                                                        |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort_noncontiguous_empty_scalar_and_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort_rejects_complex                                                                    |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                      | test_msort_out_resize_noncontiguous_alias_and_dtype_error                                     |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply_tensor_scalar_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                         | test_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                         | test_dispatch_and_compute                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                         | test_saved_hooks_and_fresh_data                                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                         | test_nondefault_stream                                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                         | test_overload_tie_gradient                                                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmedian_backward.py                         | test_global_nanmedian_special_values                                                          |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_legit_functional.py         | test_native_batch_norm_legit_functional                                                       |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                        | test_neg                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                        | test_neg_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_3d                                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_2d                                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_sum_s                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_cache_invalidation                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_ragged_idx                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_3d                                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_zero_length                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_ragged_idx                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                  | test_nested_from_padded_tensor_backward_needs_input_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_accuracy_nested_tensor_strides                                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_stored_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_stored_transposed                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_empty_nested                                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_scalar_nesting                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_cpu_nested                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_non_nested_error                                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_dispatch_stability                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                      | test_nested_tensor_strides_registered_on_autograd_key                                         |      1 |      0 |       0 |        1 |
| tests/test_new_ones.py                                   | test_new_ones                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_new_ones.py                                   | test_new_ones_different_size                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                          | test_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                          | test_dispatch_and_compute                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                          | test_saved_hooks_and_fresh_data                                                               |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_backward.py                          | test_nondefault_stream                                                                        |      1 |      0 |       0 |        1 |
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
| tests/test_layer_norm.py                                 | test_native_layer_norm_mthreads_outlier_mean                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_mthreads_vendor_dispatch                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_contract                                                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_strides                                                                        |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_special_values                                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_real_shape                                                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_errors                                                                         |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_exact_segments                                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_core_shapes                                                                    |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_large_normalized_extents                                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_saved_statistics_backward                                                     |      0 |      0 |       1 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_dispatcher                                                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_small_boundaries                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_integer_dtype_raises                                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                           | test_linalg_tensorinv_complex_dtype_raises                                                    |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter_backward.py                    | test_accuracy_masked_scatter_backward_persistent                                              |      0 |      0 |       1 |        1 |
| tests/test_minimum.py                                    | test_minimum_backward_device_guard                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8                                                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_prequantized                                                        |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_large_k_scales                                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_skinny_epilogue                                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_dense_reuse                                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_graph_updates                                                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_empty                                                                        |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_output_dtype                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_independent_and_invalid_out                                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_broadcast                                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_invalid_inputs_and_scales                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_scalar_shapes                                                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_default_dtype                                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_invalid_epilogue                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_mthreads_strided_epilogue                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_hopper_external_scales                                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_hopper_torch_interface                                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                | test_mm_w8a8_fp8_hopper_torch_rowwise                                                         |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update.py                     | test_batch_norm_with_update_backward                                                          |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                                               |    603 |      1 |     107 |      711 |
|                       filepath                       |                                  function                                   | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_nonzero_static.py                         | test_nonzero_static_dtypes                                                  |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_cases                                                   |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_argument_errors                                         |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_rejects_bool_arguments                                  |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_out                                                     |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_cuda_complex                                            |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_cuda_paths                                              |      1 |       0 |        1 |
| tests/test_not_equal_.py                             | test_accuracy_not_equal_                                                    |      1 |       0 |        1 |
| tests/test_not_equal_.py                             | test_accuracy_not_equal_scalar_                                             |      1 |       0 |        1 |
| tests/test_or_tensor.py                              | test_or_tensor                                                              |      1 |       0 |        1 |
| tests/test_pad_enum.py                               | test__pad_enum_constant                                                     |      1 |       0 |        1 |
| tests/test_pad_enum.py                               | test__pad_enum_reflect                                                      |      1 |       0 |        1 |
| tests/test_pad_enum.py                               | test__pad_enum_replicate                                                    |      1 |       0 |        1 |
| tests/test_pad_enum.py                               | test__pad_enum_circular                                                     |      1 |       0 |        1 |
| tests/test_pdist_backward.py                         | test_pdist_backward                                                         |      1 |       0 |        1 |
| tests/test_pdist_backward.py                         | test_pdist_backward_p1                                                      |      1 |       0 |        1 |
| tests/test_pdist_backward.py                         | test_pdist_backward_pinf                                                    |      1 |       0 |        1 |
| tests/test_pdist_backward.py                         | test_pdist_backward_general                                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_with_non_tensor_input                                  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_input_num1                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_input_num2                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_input_num3                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_mismatch_output_num                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_missing_input_info                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_tensor_inputs1                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_tensor_inputs2                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_outputs1                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_no_outputs2                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_illegal_dtypes                                         |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_function_schema_multiple_outputs                                       |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_without_non_tensor_args                               |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_non_tensor_args                                  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_multiple_outputs                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_broadcasting                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_broadcasting2                                    |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_predefined_out                                   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_some_predefined_out1                             |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_some_predefined_out2                             |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_bool_input_and_output                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation                                  |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer                                        |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_nd_buffer_expand                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_different_stride_order                           |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_gsl                                                   |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_0d_task                                               |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_zero_sized_task_unary                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_zero_sized_task_binary                                |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_multithread                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_with_multiprocess                                     |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_tensor_tensor                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_tensor_scalar                                      |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_broadcast                                          |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_elementwise_mixed_real_complex                                 |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_cross_tensor_tensor                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_cross_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_cross_broadcast                                                |      1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                      | test_complex_real_inputs_bypass                                             |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_forward                                       |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_no_grad_with_grad_inputs                      |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_optional_affine                               |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_large_normalized_shape                        |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_noncontiguous_fallback                        |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_rejects_mismatched_metadata                   |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_rejects_mismatched_device                     |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_validates_normalized_shape                    |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_backward                                      |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_backward_optional_affine                      |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_backward_large_normalized_shape               |      1 |       0 |        1 |
| tests/test_post_layer_norm_residual.py               | test_post_layer_norm_residual_backward_residual_only                        |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put_                                                                   |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__negative_index                                                    |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__non_contiguous                                                    |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__non_contiguous_narrow_accumulate                                  |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__index_source_diff_shapes                                          |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__integer                                                           |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__accumulate_duplicates                                             |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__dtypes                                                            |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__narrow_int_accumulate_wraparound                                  |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__bool_accumulate_is_logical_or                                     |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__high_rank                                                         |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__empty_self_raises                                                 |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__empty_index_is_noop                                               |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__index_out_of_range                                                |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__index_boundary_valid                                              |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__device_mismatch_raises                                            |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__index_dtype_and_numel_raise                                       |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__expanded_self_raises                                              |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__aliased_index_or_source_raises                                    |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__interleaved_views_allowed                                         |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__disjoint_views_same_storage                                       |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__strided_source                                                    |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__strided_index                                                     |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__transposed_index_and_source                                       |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__view_of_larger_storage                                            |      1 |       0 |        1 |
| tests/test_put_.py                                   | test_put__complex32_rejected                                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d                                                   |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_channels_last                                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_4d_output_is_channels_last                        |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_matches_native_cuda                               |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_3d_output_stays_contiguous                        |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_zero_batch                                        |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_extreme_values                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_padding_sentinel                                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_default_stride                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_runs_triton_kernel                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out                                               |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_resizes                                       |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_preserves_offset_and_strides                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_channels_last_out                             |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_aliasing_input                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_mismatched_qparams                            |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_rejects_per_channel_out                       |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_out_rejects_mismatched_out                        |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_invalid_params                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_invalid_shapes                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                   | test_quantized_max_pool2d_rejects_per_channel_input                         |      1 |       0 |        1 |
| tests/test_randn_like.py                             | test_randn_like                                                             |      1 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py              | test_reflection_pad1d_backward                                              |      1 |       0 |        1 |
| tests/test_relu6_.py                                 | test_relu6_                                                                 |      1 |       0 |        1 |
| tests/test_replication_pad2d.py                      | test_replication_pad2d                                                      |      1 |       0 |        1 |
| tests/test_replication_pad2d.py                      | test_replication_pad2d_out                                                  |      1 |       0 |        1 |
| tests/test_replication_pad2d.py                      | test_replication_pad2d_3d_input                                             |      1 |       0 |        1 |
| tests/test_resize.py                                 | test_resize                                                                 |      1 |       0 |        1 |
| tests/test_resize.py                                 | test_resize_                                                                |      1 |       0 |        1 |
| tests/test_router_gemm.py                            | test_router_gemm_accuracy                                                   |      1 |       0 |        1 |
| tests/test_router_gemm.py                            | test_router_gemm_output_dtype                                               |      1 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py            | test_rrelu_with_noise_functional                                            |      1 |       0 |        1 |
| tests/test_scalar_tensor.py                          | test_scalar_tensor                                                          |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm                                                      |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_fp8_core                                             |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_fp8_encodings                                        |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_scale_before_output_cast                             |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_reduction_addressing                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths                                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets                                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths                                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths_out                                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets_out                                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths_out                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets_out                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets                                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_indices_unsupported                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_normal                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_with_zero_size                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_normal                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_with_zero_size                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_normal                                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_with_zero_size                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_stride_order                                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape_empty                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape1                                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape2                                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride_empty                                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride1                                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride2                                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous_empty                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous1                                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_tile_size                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_num_warps                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_contiguous                                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_transposed_is_not_viewable                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_keeps_transposed_layout                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_unit_dims_any_stride                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_scalar_and_empty                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_matches_torch_view                                      |      1 |       0 |        1 |
| tests/test_sinc.py                                   | test_sinc                                                                   |      1 |       0 |        1 |
| tests/test_sinc.py                                   | test_sinc_                                                                  |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward                                                   |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_dispatches_to_gems                                |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_output_mask_combinations                          |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_float64_exact                                     |      1 |       0 |        1 |
| tests/test_sobol_engine_ff_.py                       | test_sobol_engine_ff_                                                       |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_vjp                                                                    |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_softshrink_boundaries                                                  |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_mixed_dtype_contract                                          |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_integral_promotion                                            |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_scalar_precision                                              |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_registered_forward_backward                                            |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_registered_backward_schema                                             |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_out_partial_overlap                                                    |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_pointwise_autograd                                                     |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_native_out                                                             |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe                                               |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_dtype                                         |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_skips_index_validation                        |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_explicit_size                                        |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_infer_size                                           |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_infer_size_trailing_empty_rows                       |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_aliases_values                                       |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_rejects_dtype_mismatch                               |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_roundtrip_to_csr                                     |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm                                                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce                                                       |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_dense_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_dense_sparse                                         |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_shape_mismatch                                       |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_non_csr                                       |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_unknown_reduce                                |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_dispatch_reaches_gems_impl                                             |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_cpu_inputs_fall_back_without_recursing                                 |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_requires_grad_rejected                                                 |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_reduce_against_aten_cpu                                                |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_mm.py              | test_sparse_semi_structured_mm                                              |      1 |       0 |        1 |
| tests/test_special_bessel_y0.py                      | test_special_bessel_y0                                                      |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_special_erfc                                                           |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_special_erfc_small_int                                                 |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc                                                                   |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_                                                                  |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_byte                                                              |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_int_rejects_inplace                                               |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_value_ranges                                                      |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_params                                                            |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_broadcast                                                         |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py          | test_special_hermite_polynomial_he                                          |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py          | test_special_hermite_polynomial_he_scalar_x                                 |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py          | test_special_hermite_polynomial_he_scalar_scalar                            |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                       | test_special_log_ndtr                                                       |      1 |       0 |        1 |
| tests/test_special_ndtr.py                           | test_special_ndtr                                                           |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v                                 |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_scalar_n                        |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor             |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar             |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy                                                    |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_noncontiguous_input                                |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_strided_input                                      |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_high_rank_noncontiguous                            |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_broadcast_input                                    |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_storage_offset                                     |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_independent_storage                                |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_tail_chunk                                         |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_error_paths                                        |      1 |       0 |        1 |
| tests/test_squeeze_copy.py                           | test_squeeze_copy                                                           |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_unsupported_shell_input_dtype                                     |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_finite_extremes                                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_window_promotes_low_precision_input                               |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft                                                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center                                                            |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_torch_dispatch                                                    |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_real_output_and_complex_window_promotion                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_gradients                                                         |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_padding_and_promotion_gradients                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_signal_gradients                                            |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_lazy_views                                                        |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_chunked_forward_and_backward                                      |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_nonfinite                                                         |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_nonfinite_window_support                                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_batch_or_signal_follows_native                              |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_invalid_inputs                                                    |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_rejects_explicit_align                                     |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_default_align_odd_window_native_boundary                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_fused_complex_window_gradients                                    |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_fused_complex_window_gradients                             |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_batch_gradients                                             |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_empty_batch_gradients                                      |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims                                                               |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_negative_dims                                                 |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_non_contiguous                                                |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_scalar_and_empty                                              |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_storage_offset_preserved                                      |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_shares_storage                                                |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_autograd                                                      |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_invalid_dims                                                  |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh                                                                   |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_                                                                  |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_backward                                                          |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward                                           |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_noncontiguous                             |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_empty                                     |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_invalid_workspace                         |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_out                                       |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_out_resize                                |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_dense_layout                                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_cross_dtype_cast                                     |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_ignores_input_metadata                               |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_grad_view                                            |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_cast_boundaries                                      |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_special_values                                       |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_backward                                             |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_input                                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_uncoalesced                                   |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_empty_domain                                  |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_compressed                                    |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_masked_grad_integer                                  |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_masked_grad_dense_input                              |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_rejects_non_tensor_grad                              |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_rejects_invalid_masked_grad                          |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_complex                                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy                                                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_scalar                                         |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_same_dim_does_not_alias                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_transpose_copy_invalid_dims                                            |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_float8                                         |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                     | test_patch_missing_nearbyint_uses_rint                                      |      1 |       0 |        1 |
| tests/test_unfold_backward.py                        | test_unfold_backward                                                        |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_int                                             |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_float                                           |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_edge                                            |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_wide_rows                                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward                                            |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_grad_input                                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_layout                                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_impulse                                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_resize                                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_invalid                                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_out_error                                  |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_deterministic                              |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_nonfinite_cpu_reference                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_fp64_opmath                                |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_extreme_positive_scale                     |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                     | test_upsample_nearest1d                                                     |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py               | test_upsample_nearest_exact2d                                               |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py               | test_upsample_nearest_exact2d_out                                           |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args                                        |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_invalid_metadata                       |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_invalid_indices                        |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_blocks_and_long_rows                   |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_metadata_parity                        |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_dispatch                               |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander                                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_non_contiguous                                                  |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int                                                             |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int64_large                                                     |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_values                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_fp64                                                            |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_complex                                                         |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_zero_n                                                          |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_n                                                      |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_invalid_rank                                                    |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_output_dtype                                                    |      1 |       0 |        1 |
| tests/test_view_copy.py                              | test_view_copy                                                              |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self                                                             |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar                                                      |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar_other                                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out                                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out_cross_device                                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_strided_storage                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_boundaries                                     |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_scalar                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_invalid_broadcast_raises_runtime_error                           |      1 |       0 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like                                                             |      1 |       0 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_ascend_paths                                            |      0 |       1 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_ascend_sparse_group_fallback                            |      0 |       1 |        1 |
| tests/test_nonzero_static.py                         | test_nonzero_static_ascend_bfloat16_special_values                          |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                      | test_dynamic_function_int64_index                                           |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                    | test_rms_norm_w8a16_int8                                                    |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                    | test_rms_norm_w8a16_int8_ragged_shapes                                      |      0 |       1 |        1 |
| tests/test_router_gemm.py                            | test_router_gemm_unaligned_base                                             |      0 |       1 |        1 |
| tests/test_router_gemm.py                            | test_router_gemm_negative_views                                             |      0 |       1 |        1 |
| tests/test_router_gemm.py                            | test_router_gemm_ascend_negative_views                                      |      0 |       1 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_input_device_guard                                            |      0 |       1 |        1 |
| tests/test_special_erfc.py                           | test_special_erfc_float8                                                    |      0 |       1 |        1 |
| tests/test_stft.py                                   | test_stft_ascend_complex_half_promotion                                     |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected                     |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding                   |      0 |       1 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_overlapping_output_rejected                    |      0 |       1 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_graph_reloads_inputs                           |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_launch_core_dim_limit                                       |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_factory_capped_grid_exact                                   |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_ascend_review_options                                       |      0 |       1 |        1 |
| TOTAL                                                |                                                                             |    349 |      19 |      368 |
