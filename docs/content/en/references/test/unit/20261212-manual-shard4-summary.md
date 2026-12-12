|                    filepath                     |                                           function                                            | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py             | test_override_call_count_snapshots_and_all_skip_restore                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_basic_override                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_multiple_overrides                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_restore_single_op                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_restore_all                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_context_manager                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_list_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_override_from_file                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_override_batch_from_files                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_override_nonexistent_file                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_override_missing_function                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_restore_without_override                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_operator_with_kwargs                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_concurrent_registries                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestDynamicOpOverride.test_override_special_ops                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestCLIOverride.test_parse_override_spec_colon                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestCLIOverride.test_parse_override_spec_equals                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestCLIOverride.test_parse_override_spec_invalid                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestCLIOverride.test_load_override_config_yaml                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestCLIOverride.test_load_override_config_json                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestCLIOverride.test_load_override_config_missing_file                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestIntegrationScenarios.test_ab_testing_scenario                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestIntegrationScenarios.test_progressive_override                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestPytestIntegration.test_override_option_registered                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestPytestIntegration.test_override_applied_through_cli                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestPytestIntegration.test_override_config_file_applied_through_cli                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestPytestIntegration.test_no_override_leaves_default_implementation                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestPytestIntegration.test_missing_operator_is_available_during_collection                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py             | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_computes_requested_metrics_and_preserves_duplicate_shapes                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_reads_v2_rows_and_rounds_only_serialized_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_private_rows_map_platform_key_to_public_model_column                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_v3_requires_identical_benchmark_protocols                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_v3_protocol_is_preserved_in_comparison_output                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_rejects_ambiguous_or_incompatible_source_rows                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_keeps_invalid_measurements_but_omits_derived_metrics                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_cli_writes_baseline_and_ours_columns                                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_rejects_cross_platform_comparison                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_comparison_requires_platform_identity                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py          | test_rejects_different_workload_dimension_schemas                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d                                                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_public                                                               |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_4d_input                                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_dispatch_kernels                                                     |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_out_4d_input                                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_public_out_overload                                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_public_out_overload_4d_input                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py              | test_adaptive_avg_pool3d_public_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test__list_to_tensor.py                   | test_accuracy__list_to_tensor                                                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py          | test__saturate_weight_to_fp16                                                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py          | test__saturate_weight_to_fp16_extreme_values                                                  |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py          | test__saturate_weight_to_fp16_boundary                                                        |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py          | test__saturate_weight_to_fp16_nan                                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_default_form                                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_dtype_conversion                                                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_dtype_conversion_float64                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_int_overload_keeps_input_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_hybrid                                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_backward_hybrid                                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_backward_all_single                                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_special_values                                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_special_values_dtype_conversion                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_rejects_dtype_in_default_form                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_rejects_half_to_float                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_rejects_out_of_range_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_rejects_zero_dim_input                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_rejects_dense_input                                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                   | test_sparse_softmax_dispatch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                          | test_absolute                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                          | test_absolute_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                          | test_absolute__non_contiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d_backward.py      | test_adaptive_avg_pool2d_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                          | test_add_relu                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addcmul_.py                          | test_addcmul_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py             | test_affine_grid_generator                                                                    |      1 |      0 |       0 |        1 |
| tests/test_amax.py                              | test_amax                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_amax.py                              | test_amax_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_amax.py                              | test_amax_backward_ties                                                                       |      1 |      0 |       0 |        1 |
| tests/test_amax.py                              | test_amax_backward_registered_dispatch                                                        |      1 |      0 |       0 |        1 |
| tests/test_amax.py                              | test_amax_backward_noncontiguous_and_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_amax.py                              | test_amax_backward_single_kernel                                                              |      1 |      0 |       0 |        1 |
| tests/test_any.py                               | test_any                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_any.py                               | test_any_dims                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_any.py                               | test_any_dim                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_out_integer_rejects                                                               |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_boundaries_and_out_of_domain                                                      |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_empty_and_scalar                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_range                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_special_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_noncontiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_zero_size                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin__range                                                                            |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin__inplace_identity                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin__noncontiguous                                                                    |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin__zero_size                                                                        |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_out_range                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_out_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arcsin.py                            | test_arcsin_out_zero_size                                                                     |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                          | test_argwhere                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                          | test_argwhere_edge_shapes                                                                     |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                          | test_argwhere_special_inputs                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_out_integer_rejects                                                                |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_range                                                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_integer                                                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_all_integer                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_boundary_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_noncontiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_zero_size                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_out_range                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_out_noncontiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                             | test_atan2_out_zero_size                                                                      |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward_dispatch.py           | test_backward_real_dispatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward_dispatch.py           | test_backward_uses_gems_compute                                                               |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward_dispatch.py           | test_inplace_saved_version_is_checked                                                         |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                | test_non_nvidia_heuristic_import_failure_does_not_fallback                                    |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                | test_mthreads_softmax_non_inner_uses_mthreads_heuristic                                       |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                  | test_batch_norm_elemt                                                                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update                                                                   |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update_non_contiguous_params                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update_requires_running_stats                                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update_param_size_mismatch                                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update_empty_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py     | test_binary_cross_entropy_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py     | test_binary_cross_entropy_backward_weighted                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift.py                | test_bitwise_left_shift                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar_extremes                                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar_tensor_bounds                                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar_                                                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar__tensor_bounds                                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar__extremes                                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                | test_bitwise_xor_scalar__bool_edge                                                            |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                         | test_bucketize                                                                                |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                         | test_bucketize_right                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                         | test_bucketize_int32                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                         | test_bucketize_boundary_cases                                                                 |      1 |      0 |       0 |        1 |
| tests/test_bucketize.py                         | test_bucketize_noncontiguous_input                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                          | test_cast_Int                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                          | test_cast_Int_strided                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                          | test_cast_Int_dense_extra                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                          | test_cast_Int_sparse_coo                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cast_Int.py                          | test_cast_Int_sparse_empty                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                             | test_cdist                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                             | test_cdist_batched_mm                                                                         |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                             | test_chalf_real                                                                               |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                             | test_chalf_complex                                                                            |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                             | test_chalf_real_low_precision                                                                 |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward_expanded_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward_strided_grad                                                              |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward_unused_chunk                                                              |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward_empty_dim                                                                 |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward_more_chunks_than_elems                                                    |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_backward_accumulates                                                               |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_forward_is_a_view                                                                  |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                    | test_chunk_through_dispatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_clip.py                              | test_accuracy_clip                                                                            |      1 |      0 |       0 |        1 |
| tests/test_clip.py                              | test_accuracy_clip_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_clip.py                              | test_accuracy_clip_low_precision                                                              |      1 |      0 |       0 |        1 |
| tests/test_clip.py                              | test_accuracy_clip__low_precision                                                             |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                      | test_column_stack                                                                             |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                      | test_column_stack_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                      | test_exception_column_stack                                                                   |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                      | test_column_stack_rejects_mismatched_rank                                                     |      1 |      0 |       0 |        1 |
| tests/test_conj_physical_.py                    | test_conj_physical_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py         | test_conv_depthwise2d_backward_fp32                                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py         | test_conv_depthwise2d_backward_half                                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py         | test_conv_depthwise2d_backward_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo                                                          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_flags                                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_strided_inputs                                           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_zero_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_positional_flags                                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type                                |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py   | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable_backward.py | test_convolution_overrideable_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cos.py                               | test_cos                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cos.py                               | test_cos_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                | test_cross_entropy_loss_indices                                                               |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                | test_cross_entropy_loss_probabilities                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_forward.py           | test_cudnn_attention_forward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_forward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_varying_lengths                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_padded_steps                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_empty_target                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_autograd                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_weighted_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_tensor_lengths                                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_validation_on_both_paths                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_invalid_target_layout                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_invalid_blank                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_dispatch_overloads                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_out_reuses_registered_default                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_native_autograd_scales_by_batch                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_zero_infinity                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_infeasible_alignment                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_empty_input                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_empty_axis_rejected                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_invalid_targets                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                    | test_cudnn_ctc_loss_deterministic                                                             |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                     | test_cummin_helper                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                     | test_cummin_helper_with_nan                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                     | test_cummin_helper_dim                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                         | test_dense_dim_strided                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                         | test_dense_dim_sparse_coo                                                                     |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                         | test_dense_dim_sparse_compressed                                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                         | test_dense_dim_matches_reference_table                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                         | test_dense_dim_disjoint_from_native_neighbors                                                 |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py               | test_diag_embed_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py               | test_diag_embed_backward_bridge                                                               |      1 |      0 |       0 |        1 |
| tests/test_diag_embed_backward.py               | test_diag_embed_backward_use_gems_entry                                                       |      1 |      0 |       0 |        1 |
| tests/test_digmma.py                            | test_digamma_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward_functional                                                                  |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward_negative_denominator                                                        |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward_broadcast                                                                   |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward_zero_denominator                                                            |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                      | test_div_backward_use_gems_entry                                                              |      1 |      0 |       0 |        1 |
| tests/test_dswiglu.py                           | test_dswiglu                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                         | test_embedding                                                                                |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                         | test_embedding_backward                                                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                         | test_embedding_dense_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                   | test_embedding_spmdm_matches_embedding_bag                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                   | test_embedding_spmdm_index_dtypes                                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                   | test_embedding_spmdm_noncontiguous_inputs                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                   | test_embedding_spmdm_validation                                                               |      1 |      0 |       0 |        1 |
| tests/test_equal.py                             | test_equal                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_equal.py                             | test_equal_integer_precision                                                                  |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                             | test_expm1                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                             | test_expm1_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                             | test_expm1_backward_expanded_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                             | test_expm1_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                             | test_expm1_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py  | test_accuracy_fake_quantize_per_channel_affine                                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py  | test_accuracy_fake_quantize_per_channel_affine_multi_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py  | test_accuracy_fake_quantize_per_channel_affine_half_to_even                                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py  | test_accuracy_fake_quantize_per_channel_affine_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout_                                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout__identity                                                          |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout__p_one_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout__empty_returns_input                                               |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout__noncontiguous                                                     |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout__invalid_probability                                               |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py            | test_feature_alpha_dropout__requires_two_dimensions                                           |      1 |      0 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py        | test_fill_mem_eff_dropout_mask_                                                               |      1 |      0 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py        | test_fill_mem_eff_dropout_mask__value_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py        | test_fill_mem_eff_dropout_mask__inplace                                                       |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                            | test_accuracy_fliplr                                                                          |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                            | test_accuracy_fliplr_non_float                                                                |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                            | test_accuracy_fliplr_low_precision                                                            |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                            | test_accuracy_fliplr_noncontiguous                                                            |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                            | test_fliplr_rejects_inputs_with_fewer_than_two_dims                                           |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                              | test_fmin                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                              | test_fmin_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py           | test_large_foreach_reduction_on_device                                                        |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py    | test_accuracy_fractional_max_pool3d_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                        | test_fused_adam                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                        | test_fused_adam_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                        | test_fused_adam_amsgrad_history                                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                        | test_fused_adam_grad_scale                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                        | test_fused_adam_preserves_inputs_with_grad_scale                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm_no_weight                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm_aten_dispatch                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm_backward_multidim                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm_multidim_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                    | test_fused_rms_norm_backward_no_weight                                                        |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                | test_ge                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                | test_ge_scalar                                                                                |      1 |      0 |       0 |        1 |
| tests/test_glu.py                               | test_glu                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_glu.py                               | test_glu_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler                                                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_oh_ne_iw                                                                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_nearest_half_integer                                                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_dim_one_reflection                                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_5d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_5d_varied_output                                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_out_of_range_grid                                                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_empty_output                                                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler.py                      | test_grid_sampler_error_paths                                                                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm.py                        | test_grouped_mm                                                                               |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                | test_hadamard_transform                                                                       |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                | test_hadamard_transform_mn                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                | test_hadamard_transform_mn_scale                                                              |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                | test_hadamard_transform_mn_leading_dims                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                          | test_hardtanh                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                          | test_hardtanh_explicit                                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                          | test_hardtanh_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                          | test_hardtanh_out_explicit                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                          | test_hardtanh_special_values                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                          | test_hardtanh_out_special_values                                                              |      1 |      0 |       0 |        1 |
| tests/test_hinge_embedding_loss.py              | test_hinge_embedding_loss                                                                     |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                        | test_huber_loss                                                                               |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                        | test_huber_loss_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                           | test_igamma_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add                                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_contiguous_suffix                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_inplace_contiguous_suffix                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_invalid_index                                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_empty_index                                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_repeated_indices                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_short_invalid_preserves_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_multiblock_bounds                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_int32_wide_bound                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_inplace_rejects_expanded_destination                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_bf16_repeated_exact_sum                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_bf16_high_precision_reference                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_alias_byte_ranges                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_empty_validates_alpha                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_layout_contract                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_empty_contract                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_rejects_invalid_metadata                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_scalar_contract                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_alias_contract                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_lazy_negative_values                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_lazy_negative_index                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_inplace_alias_views                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_revalidates_mutated_index                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_rejects_device_mismatch                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_large_source_address                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_bf16_preserves_fp32_alpha                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_fp16_rejects_finite_alpha_overflow                                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_singleton_noncanonical_stride                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                         | test_index_add_backward                                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py             | test_index_select_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py             | test_index_select_backward_1d                                                                 |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_result_is_independent_of_input_storage                                          |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_out_resizes_buffer                                                              |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_out_writes_through_strided_buffer                                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_reads_layout                                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_per_channel_quantization                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_extreme_qparams                                                                 |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_storage_boundaries                                                              |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_quantized_special_values                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_degenerate_shape                                                                |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_out_degenerate_shape                                                            |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_rejects_non_quantized_dtype                                                     |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_rejects_non_tensor_argument                                                     |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                          | test_int_repr_out_rejects_mismatched_dtype                                                    |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                      | test_is_same_size                                                                             |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                      | test_is_same_size_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                      | test_is_same_size_scalar_tensor                                                               |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                            | test_isreal                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                            | test_isreal_special_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                            | test_isreal_non_contiguous                                                                    |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                            | test_isreal_empty                                                                             |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                            | test_isreal_conj_bit                                                                          |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                          | test_kthvalue                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                          | test_kthvalue_default_dim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                          | test_kthvalue_invalid_dim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                          | test_kthvalue_empty_tensor                                                                    |      1 |      0 |       0 |        1 |
| tests/test_le_.py                               | test_le_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_le_.py                               | test_le_scalar_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                           | test_missing_lgamma_uses_fallback                                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                           | test_fallback_lgamma                                                                          |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                           | test_lgamma                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                           | test_lgamma_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                           | test_lgamma_byte_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                      | test_linalg_cross                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                      | test_linalg_cross_noncontiguous_input_and_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                      | test_linalg_cross_rejects_different_input_ranks                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                      | test_linalg_cross_conjugated_view                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                     | test_linalg_inv_ex                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                     | test_linalg_inv_ex_singular                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                     | test_linalg_inv_ex_check_errors                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py               | test_linalg_lu_factor_ex                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py               | test_linalg_lu_factor_ex_check_errors                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py               | test_linalg_lu_factor_ex_singular                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py               | test_linalg_lu_factor_ex_zero_pivot                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py               | test_linalg_lu_factor_ex_check_errors_raises                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py               | test_linalg_lu_factor_ex_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_default_identity                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_float64_tolerance_precision                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_well_separated_spectrum                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_rank_deficient                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_shapes                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_matches_adjoint                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_tolerance_combinations                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_per_batch_tolerance                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_broadcast_tolerance                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_false                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_true                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_order_33                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_general_large_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_general_dense_low_rank                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_out_wrong_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_out_wrong_device                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_official_dtype_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_negative_tolerances                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_extreme_scales                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_tolerance_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_large_hermitian_deflated                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_large_hermitian_batched                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_empty_validates_tolerances                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve.py                      | test_linalg_solve                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve.py                      | test_linalg_solve_batched                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                     | test_linalg_vecdot                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_vecdot.py                     | test_linalg_vecdot_out                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_.py                              | test_log_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_.py                              | test_log_large_inplace                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_.py                              | test_log_special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_.py                              | test_log_noncontiguous                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_.py                              | test_log_empty                                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_.py                              | test_log_unsupported_dtype_raises                                                             |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2                                                                               |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_non_finite                                                                    |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_broadcast                                                            |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_single_sided                                                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_equals_and_steps                                                     |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_non_finite                                                           |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_noncontiguous                                                        |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_registered_autograd_key                                              |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_functional                                                           |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_empty_and_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_accuracy_matches_native                                              |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                        | test_logaddexp2_backward_rejects_complex                                                      |      1 |      0 |       0 |        1 |
| tests/test_logit.py                             | test_logit                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_logit.py                             | test_logit_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_logit.py                             | test_logit_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_logit.py                             | test_logit_out_non_contiguous_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                               | test_lt_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                               | test_lt_scalar_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py  | test_make_per_tensor_quantized_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py  | test_make_per_tensor_quantized_tensor_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py  | test_make_per_tensor_quantized_tensor_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py  | test_make_per_tensor_quantized_tensor_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                    | test_masked_softmax_mask_type_2                                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                    | test_masked_softmax_mask_type_1                                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                    | test_masked_softmax_mask_type_0                                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax.py                    | test_masked_softmax_dispatch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                      | test_matrix_power                                                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                      | test_matrix_power_negative                                                                    |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                      | test_matrix_power_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d                                                                             |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_backward_public_entry                                                       |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_backward_unbatched                                                          |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_backward_non_contiguous_grad_output                                         |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_backward_conflicting_indices                                                |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_backward_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_max_unpool2d.py                      | test_max_unpool2d_rejects_indices_shape_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_mish.py                              | test_mish                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mish.py                              | test_mish_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_mish.py                              | test_mish_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py             | test_moe_load_balance_loss_matches_reference                                                  |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py             | test_tle_path_with_irregular_large_shape                                                      |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py             | test_noncontiguous_logits_and_mask                                                            |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py             | test_all_masked_tokens_return_zero                                                            |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py             | test_default_top_k_is_two                                                                     |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py             | test_moe_load_balance_loss_validation                                                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss                                                                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_target_patterns                                                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_default_reduction                                                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_extra_reduction_values                                            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_noncontiguous                                                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_backward_duplicate_targets                                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_backward_strided_grad_out                                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_backward_large_class_count                                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_empty_batch                                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_class_count                                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_class_split_path                                                  |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_special_values                                                    |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_out_of_range_target                                               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_out_dtype                                                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_out_invalid                                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_invalid_input_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_invalid_target_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_invalid_target_shape                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_invalid_reduction                                                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss.py            | test_multilabel_margin_loss_invalid_rank                                                      |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                         | test_special_multigammaln                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma_.py                         | test_mvlgamma_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_nansum_backward.py                   | test_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nansum_backward.py                   | test_dispatch_and_compute                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nansum_backward.py                   | test_saved_hooks_and_fresh_data                                                               |      1 |      0 |       0 |        1 |
| tests/test_nansum_backward.py                   | test_nondefault_stream                                                                        |      1 |      0 |       0 |        1 |
| tests/test_nansum_backward.py                   | test_infinite_input_gradient                                                                  |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_dispatch_and_compute                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_saved_hooks_and_fresh_data                                                               |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_nondefault_stream                                                                        |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_groupnorm_padded_batches                                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_hw1_fixed_seed_fp64_derivative                                                           |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_hw1_nearly_constant_groups                                                               |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py        | test_disabled_outputs_launch_no_unused_kernel                                                 |      1 |      0 |       0 |        1 |
| tests/test_negative.py                          | test_negative                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py           | test_nested_tensor_from_mask                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py           | test_nested_tensor_from_mask_no_mask_check                                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py           | test_nested_tensor_from_mask_mask_check_raises                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py  | test_nested_view_from_buffer_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py  | test_nested_view_from_buffer_backward_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py  | test_nested_view_from_buffer_backward_autograd_chain                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_backward.py  | test_nested_view_from_buffer_backward_bridge                                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter                                                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_out                                                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_out_none                                                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_inplace_is_self                                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_rejects_out                                                                    |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_edge_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_nan                                                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_infinity                                                                       |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                         | test_nextafter_small_values                                                                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_pretune.py                  | test_report_conversion_requires_platform_identity                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_environment_snapshot_records_model_resolution_controls                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mul_shape_loader_aligns_optional_rhs_before_count                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mul_keeps_legacy_contract_dispatch                                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_route_platform_matches_default_manifest_catalog                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mm_executor_resolves_route_before_tuner_lookup                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_worker_routes_actual_tensors_once_before_binding                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_hopper_atomic_splitk_is_a_model_route                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_operator_yaml_rejects_device_placement_policy                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_operator_yaml_rejects_arbitrary_invocation                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_shared_safe_references_cover_fields_shapes_and_invoke_args                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_shared_safe_references_reject_forward_dependencies_and_calls                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_operator_yaml_rejects_unknown_identity_namespace                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_public_operator_resolution_reports_missing_callable                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_load_new_shape_spec_with_optional_count                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_load_legacy_shape_desc_without_count                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_shape_validation_is_strict                                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_variant_resolution_follows_public_mm_priority                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mm_variant_filter_is_deferred_until_tensor_routing                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_mm_parent_percentage_limit_applies_to_raw_recipes                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_percentage_shape_limit_rejects_zero_resolved_shapes                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_max_shapes_parser_accepts_counts_and_percentages                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_max_shapes_parser_rejects_invalid_limits                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_count_sort_requires_count                                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_random_sort_is_reproducible                                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_cli_defaults_and_sort_parser                                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_merge_sqlite_shards_preserves_existing_rows                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_worker_success_and_failure_rows_use_platform_key                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_generic_scheduler_prepares_cases_from_operator_yaml                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_public_batch_api_returns_input_order_and_fail_fast_state                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                  | test_sqlite_url_classification                                                                |      0 |      0 |       1 |        1 |
| tests/test__sparse_softmax.py                   | test__sparse_softmax_rejects_fp8_in_default_form                                              |      0 |      0 |       1 |        1 |
| tests/test_clip.py                              | test_accuracy_clip_fp8                                                                        |      0 |      0 |       1 |        1 |
| tests/test_clip.py                              | test_accuracy_clip__fp8                                                                       |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                         | test_index_add_graph_replay                                                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_fp64_rejected                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large                         |      0 |      0 |       1 |        1 |
| tests/test_metax_index_offset.py                | test_metax_index_large_state_stride                                                           |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update_backward                                                          |      0 |      1 |       0 |        1 |
| TOTAL                                           |                                                                                               |    569 |      1 |      49 |      619 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nll_loss_nd.py                            | test_nll_loss_nd_forward                                                 |      1 |       0 |        1 |
| tests/test_nll_loss_nd.py                            | test_nll_loss_nd_backward                                                |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                        | test_norm_except_dim                                                     |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                        | test_norm_except_dim_dim                                                 |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                        | test_norm_except_dim_pow                                                 |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T                                                             |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_shares_storage                                              |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_low_rank_distinct_object                                    |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_strided_and_expanded                                        |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_lazy_conj_bit_forwarded                                     |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_autograd                                                    |      1 |       0 |        1 |
| tests/test_numpy_T.py                                | test_numpy_T_rejects_non_tensor                                          |      1 |       0 |        1 |
| tests/test_outer.py                                  | test_outer                                                               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_single                               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_multi                                |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_infers_terminal_total_L              |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_empty_output                         |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_noncontiguous_dense                  |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_float64_preserves_bits               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_float16_preserves_bits               |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_validation                           |      1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py         | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets          |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_                                                      |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_default_params                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_mean_std                                              |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_inplace_semantics                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_empty                                                 |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_batched_key                                           |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_stream_continuity                                     |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_large_offset                                          |      1 |       0 |        1 |
| tests/test_philox_normal_.py                         | test_philox_normal_statistics                                            |      1 |       0 |        1 |
| tests/test_poisson.py                                | test_poisson                                                             |      1 |       0 |        1 |
| tests/test_poisson.py                                | test_poisson_varying_rates                                               |      1 |       0 |        1 |
| tests/test_poisson.py                                | test_poisson_large_lambda                                                |      1 |       0 |        1 |
| tests/test_poisson.py                                | test_poisson_zero_rate                                                   |      1 |       0 |        1 |
| tests/test_prelu_kernel.py                           | test_prelu_kernel                                                        |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor                                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out                                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_half_way_values                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_rejects_non_float32                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_empty                                           |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_dtype_mismatch                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_shape_mismatch                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_memory_format                                   |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_public_entry_keeps_layout                       |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_zero_point_range                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_contiguous_unchanged                            |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_matches_native_layout                       |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_preserves_offset_and_strides                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_mismatched_qparams                          |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_rejects_per_channel_out                     |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_aliasing_input                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_uses_triton_not_native_copy                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_rejects_internally_overlapping_out          |      1 |       0 |        1 |
| tests/test_rand.py                                   | test_rand                                                                |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel                                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_contiguous_view_path                                          |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_copy_path                                                     |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_copy_path_ranks                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_complex                                                       |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_lazy_conj_bit_kept_on_view_path                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_neg_materialized_value                                        |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_autograd                                                      |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_rejects_non_tensor                                            |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_rejects_sparse_layout                                         |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d                                                    |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_list_padding                                       |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_empty_padding                                      |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_4d_input                                           |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_out                                                |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm                                                              |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_                                                             |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward                                                     |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_bfloat16_dot_rounding                               |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_unclipped                                           |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_replication_pad3d.py                      | test_replication_pad3d                                                   |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_grow                                          |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_identity                                      |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_to_dense_dims                           |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_change_dims                             |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_nonempty_dense_template_raises                |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_shrink_raises                                 |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__unsupported_layouts                               |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__storage_alias                                     |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__hybrid                                            |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell                                              |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_non_contiguous                               |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_zero_sized                                   |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_invalid_input                                |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_complex_rejected                             |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_autograd_graph                               |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_keyword_arguments                            |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack                                                           |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_zero_sized_trailing_dims                                  |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_memory_format                                             |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_mixed_dtype_promotion                                     |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out                                                       |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_memory_format                                         |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_resize                                                |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_dtype_cast                                            |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_non_castable_dtype_raises                             |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_device_mismatch_raises                                |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_overlapping_input_raises                              |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_shape_mismatch_raises                                     |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_empty_list_raises                                         |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt                                                               |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_                                                              |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward                                                      |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_flash_attention                                  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_legacy                                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_legacy_backward                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_square_qk_even_mn                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_nonsquare_qk                           |      1 |       0 |        1 |
| tests/test_select_backward.py                        | test_select_backward                                                     |      1 |       0 |        1 |
| tests/test_select_backward.py                        | test_select_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_select_backward.py                        | test_select_backward_small_and_edge                                      |      1 |       0 |        1 |
| tests/test_sigmoid.py                                | test_sigmoid                                                             |      1 |       0 |        1 |
| tests/test_sigmoid.py                                | test_sigmoid_                                                            |      1 |       0 |        1 |
| tests/test_sigmoid.py                                | test_sigmoid_backward                                                    |      1 |       0 |        1 |
| tests/test_sinh.py                                   | test_sinh                                                                |      1 |       0 |        1 |
| tests/test_sinh.py                                   | test_sinh_large_values                                                   |      1 |       0 |        1 |
| tests/test_sinh.py                                   | test_sinh_                                                               |      1 |       0 |        1 |
| tests/test_slow_conv2d_forward.py                    | test_slow_conv2d_forward                                                 |      1 |       0 |        1 |
| tests/test_sobol_engine_initialize_state_.py         | test_sobol_engine_initialize_state_                                      |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort                                                                |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable                                                         |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_explicit_size                                     |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_infer_size                                        |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_blocksize                                         |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                      | test_sparse_bsr_tensor_rejects_wrong_layout                              |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe                                            |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_hybrid                                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_dtype                                      |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_skips_index_validation                     |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl                                               |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_selector                                      |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_dense_noncontiguous                           |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_strided_self                          |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_shape_mismatch                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_unknown_reduce                        |      1 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl.py                  | test_sparse_mm_reduce_impl_rejects_prod                                  |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_tile.py            | test_sparse_semi_structured_tile                                         |      1 |       0 |        1 |
| tests/test_special_bessel_y1.py                      | test_special_bessel_y1                                                   |      1 |       0 |        1 |
| tests/test_special_erfcx.py                          | test_special_erfcx                                                       |      1 |       0 |        1 |
| tests/test_special_i0.py                             | test_special_i0                                                          |      1 |       0 |        1 |
| tests/test_special_i0.py                             | test_special_i0_out                                                      |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                    | test_special_log_softmax                                                 |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                    | test_special_log_softmax_large_n                                         |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri                                                       |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri_edge_values                                           |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_special_ndtri.py                          | test_special_ndtri_unsupported_dtype                                     |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w                              |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_n_out_of_range               |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy                                               |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_different_dims                                |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_edge_cases                                    |      1 |       0 |        1 |
| tests/test_sspaddmm.py                               | test_sspaddmm                                                            |      1 |       0 |        1 |
| tests/test_sspaddmm.py                               | test_sspaddmm_out                                                        |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_tensor                                                   |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_scalar                                                   |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_tensor_                                                  |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_tensor_scalar_                                                  |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_scalar_tensor                                                   |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_scalar_scalar                                                   |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_complex                                                 |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_float_tensor                                            |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_int_tensor                                              |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_complex_int_scalar                                              |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_contract_rejects_integer_alpha_before_writes                    |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_contract_uses_result_dtype_for_alpha                            |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_contract_allows_only_cpu_scalars_across_devices                 |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_contract_rejects_bool_subtraction                               |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_integral_alpha_range_before_writes                              |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_integral_alpha_range_boundary                                   |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_integral_alpha_uses_promoted_dtype_for_inplace                  |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_integral_alpha_scalar_abi_before_dispatch                       |      1 |       0 |        1 |
| tests/test_sub.py                                    | test_sub_inplace_cpu_scalar_destination_stays_on_cpu                     |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims_                                                           |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__negative_dims                                             |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__non_contiguous                                            |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__scalar_and_empty                                          |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__aliasing                                                  |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__version_counter                                           |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__version_counter_identity                                  |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__invalid_dims                                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__expanded_overlap                                          |      1 |       0 |        1 |
| tests/test_swapdims_.py                              | test_swapdims__int_dtypes                                                |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_fwd                                                      |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_fwd_n1                                                   |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_bwd                                                      |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                   | test_thnn_fused_lstm_cell                                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                   | test_thnn_fused_lstm_cell_with_bias                                      |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured                                           |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_strided                                   |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_special_values                            |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_rank                              |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_dtype                             |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_geometry                          |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_pattern                           |      1 |       0 |        1 |
| tests/test_to_sparse_semi_structured.py              | test_to_sparse_semi_structured_rejects_non_tensor                        |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_1d                                                      |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_same_shape                                              |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_dim                                                     |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_fp64                                                    |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_broadcasting                                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mismatched_length                                       |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_invalid_dim                                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_empty_dim_skips_length_check                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_zero_size                                               |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mixed_dtype                                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex                                                 |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex_mixed                                           |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_y_broadcasting                                          |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_pair_broadcasting                                       |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward                                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_single_point                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_empty                                          |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered                                              |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered_complex                                      |      1 |       0 |        1 |
| tests/test_triu.py                                   | test_triu                                                                |      1 |       0 |        1 |
| tests/test_triu.py                                   | test_triu_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_triu.py                                   | test_triu_                                                               |      1 |       0 |        1 |
| tests/test_triu.py                                   | test_triu_inplace_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_unfold_copy.py                            | test_unfold_copy                                                         |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index                                                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_with_none_and_tensor                                   |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_bad_index_dtype                                  |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_non_broadcastable_indices                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_empty_indices                                    |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_too_many_indices                                 |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_non_contiguous_input                                   |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_non_contiguous_input_with_none                         |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_zero_dim_index_negative                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                    | test_upsample_bilinear2d                                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_with_scale                              |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_half_scale                              |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_empty                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_uint8                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_invalid_size                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward_with_scales                       |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args                              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_indices              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_metadata             |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride        |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_dispatch                     |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_compressed_axis         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_metadata           |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices    |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_large_batch                  |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var                                                        |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var_dim                                                    |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var_correction                                             |      1 |       0 |        1 |
| tests/test_vstack.py                                 | test_accuracy_vstack                                                     |      1 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                 | test_wrapped_linear_prepack                                              |      1 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                 | test_wrapped_linear_prepack_rounds_ties_to_even_and_clamps               |      1 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                 | test_wrapped_linear_prepack_rejects_invalid_shapes                       |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_strided_offset_lazy_bits                                      |      0 |       1 |        1 |
| tests/test_ravel.py                                  | test_ravel_bfloat16_lazy_neg_copy                                        |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_layout_and_crop                             |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_writes_out                                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_flash_attention_ascend_dispatch                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_ascend_d256_gradients                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_ascend_d256_cached_gradients           |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2                                                |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_tensor_wise                                    |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_out_dtype_default                              |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_use_fast_accum                                 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_rejects_bias                                   |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_matches_native                                 |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_fwd_vs_te                                                |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_bwd_vs_te                                                |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_wide_window                             |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_scale_gap                               |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    273 |      17 |      290 |
