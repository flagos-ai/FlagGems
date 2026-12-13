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
| tests/test_lt.py                                | test_lt                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                | test_lt_scalar                                                                                |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py | test_make_per_channel_quantized_tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py | test_make_per_channel_quantized_tensor_float_zero_points                                      |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py | test_make_per_channel_quantized_tensor_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py | test_make_per_channel_quantized_tensor_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py | test_make_per_channel_quantized_tensor_float_input                                            |      1 |      0 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py | test_make_per_channel_quantized_tensor_unsupported_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward_kernel_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward_mask_extremes                                            |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward_extended_dtypes                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward_preserves_layout                                         |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_masked_select_backward_broadcast_metadata                                                |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_masked_select_backward_broadcast_nonzero_storage_offset                                  |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_masked_select_backward_incompatible_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_accuracy_masked_select_backward_noncontiguous_inputs                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_masked_select_backward_errors                                                            |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_masked_select_backward_large_integer_values                                              |      1 |      0 |       0 |        1 |
| tests/test_masked_select_backward.py            | test_masked_select_backward_conjugated_grad                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp_backward.py               | test_matrix_exp_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py  | test_accuracy_max_pool3d_with_indices_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py  | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d                               |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                        | test_median_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                        | test_median_out_even_count_picks_lower_middle                                                 |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                        | test_median_out_rejects_bad_out_dtype                                                         |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                        | test_median_out_rejects_cpu_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm_backward.py        | test_miopen_batch_norm_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_repeated_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_byte_boundaries                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_run_boundaries                                                                      |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_adjacent_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_many_rows                                                                           |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_histogram_launch_boundary                                                           |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_byte_histogram_launch_boundary                                                      |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_small_rows_launch_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_mode.py                              | test_mode_large_radix_launch_boundary                                                         |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss                                                                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_forward_backward_consistency                                           |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_out_variants                                                           |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_empty_batch                                                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_unbatched_none_is_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_noncontiguous_inputs                                                   |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_rejects_invalid_reduction                                              |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_rejects_invalid_p                                                      |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_validates_shapes_and_dtypes                                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_requires_vector_target_for_2d_input                                    |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_requires_vector_weight                                                 |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_out_of_bounds_target_in_subprocess                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_backward_out_of_bounds_target_in_subprocess                            |      1 |      0 |       0 |        1 |
| tests/test_mvlgamma.py                          | test_mvlgamma                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                            | test_nansum                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                            | test_nansum_dim                                                                               |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                            | test_nansum_dim_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                            | test_nansum_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                            | test_nansum_edge                                                                              |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py           | test_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py           | test_dispatch_and_compute                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py           | test_saved_hooks_and_fresh_data                                                               |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py           | test_nondefault_stream                                                                        |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py           | test_constant_mask_scale_boundaries                                                           |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy                                                                            |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_value_ranges                                                               |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_out                                                                        |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_out_value_ranges                                                           |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_special_values                                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_non_contiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_empty                                                                      |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_rejects_unsupported_dtypes                                                 |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                     | test_neg_view_copy_rejects_non_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py               | test_nested_sum_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py               | test_nested_sum_backward_edge                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py               | test_nested_sum_backward_non_contiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer.py           | test_nested_view_from_buffer                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer.py           | test_nested_view_from_buffer_aliasing                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer.py           | test_nested_view_from_buffer_3d_components                                                    |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py  | test_new_zeros_with_same_feature_meta                                                         |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py  | test_new_zeros_with_same_feature_meta_invalid_batch_dims                                      |      1 |      0 |       0 |        1 |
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
| tests/test_mode.py                              | test_mode_histogram16_batch_boundary                                                          |      0 |      0 |       1 |        1 |
| tests/test_mode.py                              | test_mode_ascend_dispatch                                                                     |      0 |      0 |       1 |        1 |
| tests/test_multi_margin_loss.py                 | test_multi_margin_loss_hygon_reduced_routes                                                   |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update.py            | test_batch_norm_with_update_backward                                                          |      0 |      1 |       0 |        1 |
| TOTAL                                           |                                                                                               |    565 |      1 |      51 |      617 |
|                           filepath                            |                                 function                                 | passed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nll_loss_forward_backward.py                       | test_backward                                                            |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py                       | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py                       | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py                       | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py                       | test_nll_saved_weight_version_check                                      |      1 |       0 |        1 |
| tests/test_norm_backward.py                                   | test_backward                                                            |      1 |       0 |        1 |
| tests/test_norm_backward.py                                   | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_norm_backward.py                                   | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_norm_backward.py                                   | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_norm_backward.py                                   | test_optional_and_fractional_norm                                        |      1 |       0 |        1 |
| tests/test_norm_backward.py                                   | test_inference_and_training_share_forward_reduction                      |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                                    | test_nuclear_norm                                                        |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                                    | test_nuclear_norm_batch                                                  |      1 |       0 |        1 |
| tests/test_nuclear_norm.py                                    | test_nuclear_norm_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_ormqr.py                                           | test_ormqr                                                               |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_correctness                                            |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_padding_value                                          |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_empty_error                                            |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_high_rank_boundary                                     |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_large_batch_correctness                                |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_invalid_shape                                          |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_scalar_error                                           |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_noncontiguous_boundary                                 |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_mixed_device_error                                     |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_mixed_dtype                                            |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                    | test_pad_sequence_zero_output                                            |      1 |       0 |        1 |
| tests/test_permute_copy.py                                    | test_permute_copy                                                        |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py                        | test_type_promotion_default                                              |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py                        | test_type_promotion_no_opmath                                            |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py                        | test_type_promotion_int_to_float                                         |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py                        | test_type_promotion_always_bool                                          |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py                        | test_type_promotion_complex_to_long                                      |      1 |       0 |        1 |
| tests/test_pointwise_type_promotion.py                        | test_type_promotion_bool_to_long                                         |      1 |       0 |        1 |
| tests/test_prelu.py                                           | test_prelu                                                               |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_vector_coverage                                            |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_infinities                                                 |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_fp64_value_and_rank                                        |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_strides_and_shape                                          |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_scalar_input                                               |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_out_identity_resize_and_strides                            |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_native_out_under_registration                              |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_invalid_python_q                                           |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_type_validation                                            |      1 |       0 |        1 |
| tests/test_quantile_contract.py                               | test_quantile_small_vector_keepdim_out                                   |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d                                                |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_channels_last                                  |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_4d_output_is_channels_last                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_matches_native_cuda                            |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_3d_output_stays_contiguous                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_zero_batch                                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_extreme_values                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_padding_sentinel                               |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_default_stride                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_runs_triton_kernel                             |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out                                            |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_resizes                                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_preserves_offset_and_strides               |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_channels_last_out                          |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_aliasing_input                             |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_mismatched_qparams                         |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_rejects_per_channel_out                    |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_out_rejects_mismatched_out                     |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_invalid_params                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_invalid_shapes                                 |      1 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                            | test_quantized_max_pool2d_rejects_per_channel_input                      |      1 |       0 |        1 |
| tests/test_randn_like.py                                      | test_randn_like                                                          |      1 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                       | test_reflection_pad1d_backward                                           |      1 |       0 |        1 |
| tests/test_relu6_.py                                          | test_relu6_                                                              |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                          |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch               |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options           |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor                                                 |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_lazy_bits                                       |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_gradient                                        |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_invalid_shape                                   |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_tiled_copy                                      |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round                                                               |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_                                                              |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_out                                                           |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_decimals                                                      |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_decimals_half_scaled_tie                                      |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_half_to_even                                                  |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward                                                      |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_round.py                                           | test_round_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                       | test_rrelu_with_noise_backward                                           |      1 |       0 |        1 |
| tests/test_safe_softmax.py                                    | test_safe_softmax                                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                     |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_prod_launch_boundary                                 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce                                                      |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_                                                     |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out                                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_high_dim                                             |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce__high_dim                                            |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_high_dim                                         |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_high_dim_active_prefix                               |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce__high_dim_active_prefix                              |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_high_dim_active_prefix                           |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_5d_canonical_gate                                    |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_empty                                                |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce__empty                                               |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_empty                                            |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_high_contention                                      |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_nan                                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_prod_nan                                             |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_invalid_reduce                                       |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_invalid_dim                                          |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_dtype_mismatch                                   |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_prod_partial_blocks                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_inplace_prod_partial_blocks                          |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_prod_partial_blocks                              |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_two_                                                 |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn                                                                 |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out                                                             |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_                                                                |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_special_values                                                  |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_complex_extreme_values                                          |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_complex_nonfinite_values                                        |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_noncontiguous                                                   |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out_resizes_empty_tensor                                        |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out_rejects_mismatched_dtype                                    |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_empty                                                           |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_real                                                   |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_complex                                                |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_registered_dispatch                                    |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_zero_complex                                           |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_single_kernel                                          |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_backward_mixed_dtype_contract                                       |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_backward_integral_promotion                                         |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_registered_backward_schema                                          |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_out_partial_overlap                                                 |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_native_out                                                          |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_second_derivatives_input_and_incoming_gradient                      |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_double_precision_gradcheck_and_gradgradcheck                        |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_index_autograd                                                      |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_prepared_fresh_gradients                                            |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_prepared_current_stream_and_hooks                                   |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_prepared_saved_tensor_hook_layout                                   |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_slice_supplied_gradient                                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_fused_forward_layout_and_slice_defaults                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_empty_forward                                                       |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_same_device_backend_requirement                                     |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_metadata_only_backward_saves_no_tensors                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_output_inplace_mutation_then_backward                               |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm                                                                 |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_sparse_pattern                                                  |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_uncoalesced_duplicate_indices                                   |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_explicit_zero_values                                            |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_non_contiguous_mat                                              |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_zero_sized                                                      |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_low_density                                                     |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_scales_with_nnz_not_dense_size                                  |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_device_mismatch                                                 |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_invalid_inputs                                                  |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_edge_cases                                                      |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_softplus_parameters                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_backward_mixed_dtype_contract                                       |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_backward_integral_promotion                                         |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_backward_scalar_precision                                           |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_registered_backward_schema                                          |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_out_partial_overlap                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_native_out                                                          |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_identity                                   |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_prepend                                    |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_expand_sparse_dim                          |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_uncoalesced                                |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_materialises_fresh_storage                 |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_out                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_infer_size                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_conversion_and_strides                            |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_scalar_values                                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_invalid_inputs                                    |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_coalesced                                         |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_dispatch                                          |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_registration_scope                                |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_mismatched_devices                                |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_autograd                                          |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_pin_memory                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_pin_memory_rejection                              |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_large_reduction                                   |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_size_overflow                                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_cpu_transfer                                      |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_invariant_check                                   |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_explicit_size                                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_explicit_validation                               |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_explicit_pin_memory                               |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_strided                                                  |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_sparse_coo                                               |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_sparse_compressed                                        |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_matches_reference_table                                  |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_disjoint_from_native_neighbors                           |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_dispatch_sentinel                                        |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_coexistence                                              |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_bsr_bsc_coverage                                         |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_unsupported_layout_parity                                |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py                    | test_sparse_semi_structured_addmm                                        |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py                    | test_sparse_semi_structured_addmm_with_alpha_beta                        |      1 |       0 |        1 |
| tests/test_special_bessel_j0.py                               | test_special_bessel_j0                                                   |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_large                                               |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_small_positive                                      |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_negative                                            |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_mid                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                                 | test_special_gammaln                                                     |      1 |       0 |        1 |
| tests/test_special_gammaln.py                                 | test_special_gammaln_out                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                                 | test_special_gammaln_edge_cases                                          |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                   | test_special_legendre_polynomial_p                                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                   | test_special_legendre_polynomial_p_various_n                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py                      | test_special_modified_bessel_k0                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py                      | test_special_modified_bessel_k0_out                                      |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py          | test_special_shifted_chebyshev_polynomial_t                              |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py          | test_special_shifted_chebyshev_polynomial_t_scalar_n                     |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy                                                       |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy_                                                      |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_all_size_one_dims                                           |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_dim                                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_dims                                                        |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_noncontiguous_layout                                        |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_keeps_conjugate_bit                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_result_writes_through_to_input                              |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_backward                                                    |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_out_of_range_dim_raises                                     |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_out_of_range_dims_raises                                    |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_duplicate_dims_raises                                       |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_rejects_non_tensor                                          |      1 |       0 |        1 |
| tests/test_std.py                                             | test_std                                                                 |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes                                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_negative_dims                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_scalar_and_empty                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_storage_offset_preserved                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_shares_storage                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_autograd                                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_invalid_axes                                               |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_dispatch_reaches_gems_impl                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim                                                      |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_dtypes                                               |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_none                                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_out                                                  |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward                              |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |       0 |        1 |
| tests/test_tile.py                                            | test_tile                                                                |      1 |       0 |        1 |
| tests/test_transform_bias_rescale_qkv.py                      | test__transform_bias_rescale_qkv                                         |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_basic                                                     |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_with_reduction                                            |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_broadcast                                                 |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_large_reduction                                           |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_out                                                       |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw                               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw_with_offset                   |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw_edge_cases                    |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw_large                         |      1 |       0 |        1 |
| tests/test_unique_consecutive.py                              | test_accuracy_unique_consecutive                                         |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                              | test_upsample_bicubic2d                                                  |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_dtypes                               |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_precomputed_path                     |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_out                                  |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_noncontiguous_grad                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py                        | test_accuracy__upsample_nearest_exact1d                                  |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices                                  |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_invalid_indices                  |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_large_batch                      |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_invalid_metadata                 |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_dispatch                         |      1 |       0 |        1 |
| tests/test_values.py                                          | test_accuracy_values_coo                                                 |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_mutation_through_view                                        |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_strided_raises                                               |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_sparse_compressed                                            |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_unsupported_layouts_reject_like_native                       |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_non_float_dtypes_alias                                       |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_int_hybrid_alias                                             |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_requires_grad_nondifferentiable_contract                     |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_sparse_requires_grad_view_contract                           |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_dispatch_stability                                           |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy                                       |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_dtype_mapping                         |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_values                                |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_noncontiguous_batch                   |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_transposed                            |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_high_rank_noncontiguous               |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_expanded                              |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_storage_offset                        |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_independent_storage                   |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_empty                                 |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_error_paths                           |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward                                 |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_requires_contiguous             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_rejects_invalid_dim             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_empty_reduction                 |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_special_norms                   |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_double_backward                 |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero                                                                |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_                                                               |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_out                                                            |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero__non_contiguous_view                                           |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_is_functional                                                  |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_out_resizes_and_preserves_strided_storage                      |      1 |       0 |        1 |
| tests/test_reshape_from_tensor.py                             | test_reshape_from_tensor_multi_device                                    |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_weight_updates                                   |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_encodings                                        |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8                                                  |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                              | test_rms_norm_w8a16_fp8_mthreads_shapes                                  |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_inplace_extrema_special_values                       |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_sum_contention                                       |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_amin_nan_layout                                      |      0 |       1 |        1 |
| tests/test_silu_backward.py                                   | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_softplus_backward.py                               | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_device_index                                      |      0 |       1 |        1 |
| TOTAL                                                         |                                                                          |    318 |      11 |      329 |
