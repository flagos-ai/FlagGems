|                           filepath                           |                                             function                                              | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                          | test_override_call_count_snapshots_and_all_skip_restore                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_basic_override                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_multiple_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_restore_single_op                                                      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_restore_all                                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_context_manager                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_list_overrides                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_override_from_file                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_override_batch_from_files                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_override_nonexistent_file                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_override_missing_function                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_restore_without_override                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_operator_with_kwargs                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_concurrent_registries                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestDynamicOpOverride.test_override_special_ops                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestCLIOverride.test_parse_override_spec_colon                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestCLIOverride.test_parse_override_spec_equals                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestCLIOverride.test_parse_override_spec_invalid                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestCLIOverride.test_load_override_config_yaml                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestCLIOverride.test_load_override_config_json                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestCLIOverride.test_load_override_config_missing_file                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestIntegrationScenarios.test_ab_testing_scenario                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestIntegrationScenarios.test_progressive_override                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestPytestIntegration.test_override_option_registered                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestPytestIntegration.test_override_applied_through_cli                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestPytestIntegration.test_override_config_file_applied_through_cli                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestPytestIntegration.test_no_override_leaves_default_implementation                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestPytestIntegration.test_missing_operator_is_available_during_collection                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_kunlunxin_python_shim_override_only_for_cudnn_batch_norm |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_computes_requested_metrics_and_preserves_duplicate_shapes                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_reads_v2_rows_and_rounds_only_serialized_metrics                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_private_rows_map_platform_key_to_public_model_column                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_v3_requires_identical_benchmark_protocols                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_v3_protocol_is_preserved_in_comparison_output                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_rejects_ambiguous_or_incompatible_source_rows                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_keeps_invalid_measurements_but_omits_derived_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_cli_writes_baseline_and_ours_columns                                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_rejects_cross_platform_comparison                                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_comparison_requires_platform_identity                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                       | test_rejects_different_workload_dimension_schemas                                                 |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d                                                                          |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_public                                                                   |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_4d_input                                                                 |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_dispatch_kernels                                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_out_4d_input                                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_public_out_overload                                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_public_out_overload_4d_input                                             |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                           | test_adaptive_avg_pool3d_public_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test__list_to_tensor.py                                | test_accuracy__list_to_tensor                                                                     |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py                 | test__transformer_encoder_layer_fwd                                                               |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py                 | test_transformer_encoder_dense_tails                                                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_int_promote                                                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh__integer_rejects                                                                       |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_strided                                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward_empty                                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_backward_special_values                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_backward_noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_rejects_leaf_without_writing                                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_rejects_expanded_write                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_version                                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_backward_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d_backward.py                   | test_adaptive_max_pool2d_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                        | test_accuracy_addbmm_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr_backward_registered_dispatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr_backward_broadcast_input                                                                |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr_backward_single_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr_backward_noncontiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                           | test_addr_backward_empty_dimensions                                                               |      1 |      0 |       0 |        1 |
| tests/test_alpha_dropout_.py                                 | test_alpha_dropout_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_any.py                                            | test_any                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_any.py                                            | test_any_dims                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_any.py                                            | test_any_dim                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__integer_rejects                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_broadcast                                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_range                                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_integer                                                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_all_integer                                                                          |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_boundary_values                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_noncontiguous                                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2_zero_size                                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__range                                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__noncontiguous                                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_ieee                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_broadcast_strides                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_cpu_scalar_and_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_aliasing                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_binary64_range                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_layouts                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_incompatible_shape                                                           |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_offset_and_guards                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_version_guards                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_lazy_sign                                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_grad                                                                         |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_binary64_grad                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_broadcast_grad                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                        | test_arctan2__ascend_grad_axes                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py                 | test_ascend_only_uses_the_native_raw_stream_for_native_torch_npu                                  |      1 |      0 |       0 |        1 |
| tests/test_ascend_optional_native_runtime.py                 | test_ascend_registry_loads_native_only_exports_on_the_native_runtime                              |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_range                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_integer                                                                                |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_all_integer                                                                            |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_boundary_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh_zero_size                                                                              |      1 |      0 |       0 |        1 |
| tests/test_atanh.py                                          | test_atanh__integer_rejects                                                                       |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                             | test_non_nvidia_heuristic_import_failure_does_not_fallback                                        |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                             | test_mthreads_softmax_non_inner_uses_mthreads_heuristic                                           |      1 |      0 |       0 |        1 |
| tests/test_backend_heuristics.py                             | test_ascend_random_heuristics_power_of_two                                                        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                               | test_batch_norm_stats                                                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                               | test_batch_norm_stats_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_bilinear.py                                       | test_bilinear                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_left_shift.py                             | test_bitwise_left_shift                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar_extremes                                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar_tensor_bounds                                                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar__tensor_bounds                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar__extremes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar.py                             | test_bitwise_xor_scalar__bool_edge                                                                |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_category_boundaries                                                                 |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_full_dtype_grid                                                                     |      1 |      0 |       0 |        1 |
| tests/test_can_cast.py                                       | test_can_cast_registered_on_composite_key                                                         |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_empty_tensor                                                                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_matches_reference                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_single_input_is_a_copy                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_multi_tensor                                                                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_empty_participates_in_promotion                                                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_independent_stride_and_cast                                                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_overlap_guard_precedes_launch                                                        |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_empty_cast_checked_before_resize                                                     |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_shared_storage_disjoint_public                                                       |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_resize_overlap_rejected_before_metadata_change                                       |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_empty_alias_is_legal                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_fake_tensor_never_reads_storage                                                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_export_uses_custom_op                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_fake_meta_and_functionalize                                                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_meta_tensor                                                                              |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_meta_empty_operand_participates_in_promotion                                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                            | test_cat_out_meta_accepts_wider_output                                                            |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_nan_inf                                                                         |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_empty_list                                                              |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_non_tensor                                                              |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_1d_matrix                                                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_3d_tensor                                                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_mismatched_dims                                                         |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_rejects_int_dtype                                                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                   | test_chain_matmul_out_rejects_wrong_dtype                                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_one_sided                                                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_noncontiguous_input                                                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_nan_and_boundary                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_rounded_bounds                                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp_backward.py                                 | test_clamp_backward_integer_bounds                                                                |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                     | test_coalesced_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                     | test_coalesced__toggle                                                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesced_.py                                     | test_coalesced__invalid_layout                                                                    |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                    | test_concatenate                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                    | test_concatenate_empty_tensor                                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                         | test_conv3d                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                         | test_conv3d_padding                                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_rejects_triplet_hyperparameters                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_2d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_2d_dilation                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_1d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_3d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_invalid_padding                                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                               | test_convolution_mode_same_strided_raises                                                         |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_double_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_high_rank_mixed_dtype                                                           |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_expanded_grad                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_noncontiguous_input                                                             |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_broadcast_grad                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_empty                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument_noncontiguous                                                    |      1 |      0 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_keeps_cpu_autograd                                                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_bsr                                                                             |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_batched                                                                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_int32_buffer                                                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_alias_and_mutation                                                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_dispatch_stability                                                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_dispatch_sentinel                                                               |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                                   | test_crow_indices_unsupported_layout_raises                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward                                                                              |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_autograd_chain                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_non_contiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_middle_and_negative_dim                                                      |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_empty                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_scalar_input                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                                | test_cumsum_backward_use_gems_entry                                                               |      1 |      0 |       0 |        1 |
| tests/test_diag.py                                           | test_diag                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_strided                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_strided_views                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_sparse_coo                                                                               |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_sparse_compressed                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_nested                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_matches_reference_table                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_aliases_agree                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_is_dispatch_free                                                                         |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_dtype_and_device_independence                                                            |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_requires_grad_and_meta                                                                   |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_arg_validation                                                                           |      1 |      0 |       0 |        1 |
| tests/test_dim.py                                            | test_dim_with_registration_active                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_functional                                                                      |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_use_gems_entry                                                                  |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu_                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                            | test_elu_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_special_erf                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_special_erf_small_int                                                                        |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_erf                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_erf.py                                            | test_erf_                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_fast                                                                             |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_backward_                                                                        |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_inplace_version                                                                  |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_lower_tail                                                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_no_repeated_blocks                                                               |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_far_left_tail                                                                    |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                   | test_exponential_consecutive_calls_advance_generator                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_accuracy_fake_quantize_per_channel_affine_cachemask_out                                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_strides                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_rounding_and_resize                                                     |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_scaled_rounding_boundaries                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_output_alias                                                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_ascend_empty                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_extremes                                                                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_invalid                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_interleaved                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_out.py | test_cachemask_out_mask_aliases_input                                                             |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn_default_s                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr                                                                              |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_non_float                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_low_precision                                                                |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_noncontiguous                                                                |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_fliplr_rejects_inputs_with_fewer_than_two_dims                                               |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_range                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_identity_layout                                                              |      1 |      0 |       0 |        1 |
| tests/test_fliplr.py                                         | test_accuracy_fliplr_range_noncontiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_fast_path                                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_fallback_cases                                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_int_fallback                                                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_writes_through_view                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_registration_is_live                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_abs_inplace_rejects_empty_list                                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_fast_path                                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_half_to_even                                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_large_magnitude                                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_fallback_cases                                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_writes_through_view                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_registration_is_live                                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_round_inplace_rejects_empty_list                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_fast_path                                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_fallback_cases                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_int_fallback                                                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_writes_through_view                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_registration_is_live                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                         | test_foreach_sign_inplace_rejects_empty_list                                                      |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                          | test_fractional_max_pool2d                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                          | test_fractional_max_pool2d_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py        | test_functional_sym_constrain_range_for_size                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                | test_accuracy_fused_moving_avg_obs_fake_quant                                                     |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                             | test_ge                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                             | test_ge_native_nondifferentiability                                                               |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                             | test_ge_scalar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                             | test_comparisons_preserve_wide_values                                                             |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                             | test_ascend_fp64_tensor_comparisons_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                             | test_comparison_common_dtype_differs_from_arithmetic_opmath                                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d                                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_oh_ne_iw                                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_nearest_half_integer                                                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_dim_one_reflection                                                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_ascend_dtypes                                                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_strided_grid                                                                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_panel_boundary                                                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                | test_grid_sampler_2d_wide_tiles                                                                   |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_native_nondifferentiability                                                               |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_scalar_rounding_no_grad                                                                   |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_wrapped_integer_scalar                                                                    |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                             | test_gt_scalar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                      | test_hardswish_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                      | test_hardswish                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                      | test_hardswish_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                      | test_hardswish_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_heaviside_.py                                     | test_heaviside_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                         | test_accuracy_hstack                                                                              |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                         | test_exception_hstack                                                                             |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                           | test_iand                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                           | test_iand_scalar_int                                                                              |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                           | test_iand_scalar_bool                                                                             |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col_ascend_dynamic                                                                        |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col_ascend_invalid_geometry                                                               |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col_ascend_defaults                                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col_ascend_payloads                                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col_ascend_gradient                                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                         | test_im2col_ascend_negative_views                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                   | test_index_select                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                   | test_index_select_non_contiguous_index                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_select.py                                   | test_index_select_empty_index_and_empty_input                                                     |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse_batch                                                                                |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse_requires_pivoting                                                                    |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse_identity_product                                                                     |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse_noncontiguous                                                                        |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse_empty                                                                                |      1 |      0 |       0 |        1 |
| tests/test_inverse.py                                        | test_inverse_unsupported_dtype                                                                    |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                       | test_isfinite                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                       | test_isfinite_ascend_large_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                 | test_jagged_to_padded_dense_forward                                                               |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                 | test_jagged_to_padded_dense_forward_padding                                                       |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                            | test_le_                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                            | test_le_scalar_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_value_ranges                                                                          |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma__value_ranges                                                                         |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_well_ranges                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma__well_ranges                                                                          |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_large_positive                                                                        |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma__large_positive                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_negative_poles                                                                        |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_special_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma__special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_missing_lgamma_uses_fallback                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_fallback_lgamma                                                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                        | test_lgamma_byte_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                   | test_linalg_cross                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                   | test_linalg_cross_noncontiguous_input_and_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                   | test_linalg_cross_rejects_different_input_ranks                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                              | test_linalg_ldl_factor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                | test_linalg_lu_solve                                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                | test_linalg_lu_solve_batched                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                               | test_accuracy_linalg_multi_dot                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                               | test_accuracy_linalg_multi_dot_out                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                               | test_accuracy_linalg_multi_dot_out_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                               | test_error_linalg_multi_dot_requires_two_tensors                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                                  | test_linalg_vander                                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                                  | test_linalg_vander_with_N                                                                         |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_value_ranges                                                                           |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p__value_ranges                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_backward_matches_aten_rounding                                                         |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                          | test_log1p_backward_via_torch_dispatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                            | test_log_sigmoid_forward                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                            | test_log_sigmoid_forward_known_values                                                             |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                     | test_logical_or                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                     | test_logical_or_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                             | test_lt                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                             | test_lt_scalar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter                                                                      |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_                                                                     |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_broadcasts_input                                                              |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_strided_inplace                                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_boolean_tail_public                                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_empty                                                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_empty_                                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_non_contiguous_                                                      |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_accuracy_masked_scatter_non_contiguous_empty_                                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_negative_views                                                                |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_strided_negative_views                                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_first_tile_and_tail                                                           |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_preserves_cpu_negative_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_exact_source_pair                                                             |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_dynamic_shape                                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_bias_before_rounding                                                               |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_transposed_product_exact_bias                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_panel_rounding                                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_bias_after_cross_panel_cancellation                                                |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_empty_k_bias_zero_sign                                                             |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_shared_storage                                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_large_grid_stride                                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_invalid_shapes                                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_negative_views                                                                     |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_tied_maxima                                                     |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_expanded_grad                                                   |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_with_indices_backward_entry                                              |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_large_half_scatter                                              |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_public_entry                                                    |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_unbatched                                                       |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                           | test_mish                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                           | test_mish_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_mish.py                                           | test_mish_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_repeated_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_byte_boundaries                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_run_boundaries                                                                          |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_adjacent_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_many_rows                                                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_histogram_launch_boundary                                                               |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_byte_histogram_launch_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_small_rows_launch_boundary                                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_histogram16_batch_boundary                                                              |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_large_radix_launch_boundary                                                             |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_ascend_dispatch                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_autograd                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_matches_value_selecting_helper                                                 |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_gradient_attribution                                                           |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_repeated_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_expanded_grad                                                                  |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_dim0_noncontiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                           | test_mode_backward_empty_rows                                                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss                                                                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_forward_backward_consistency                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_out_variants                                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_empty_batch                                                                |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_unbatched_none_is_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_noncontiguous_inputs                                                       |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_rejects_invalid_reduction                                                  |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_rejects_invalid_p                                                          |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_validates_shapes_and_dtypes                                                |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_requires_vector_target_for_2d_input                                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_requires_vector_weight                                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_out_of_bounds_target_in_subprocess                                         |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_backward_out_of_bounds_target_in_subprocess                                |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                            | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                            | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                            | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                            | test_negative_bit_incoming_gradient                                                               |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                     | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                     | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                     | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                     | test_groupnorm_padded_batches                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                     | test_disabled_outputs_launch_no_unused_kernel                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_basic                                              |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_int64_sizes                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths                             |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_zero_components                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_int32_truncation                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read                            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_dtype_error                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_dim_error                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor                           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py      | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                   | test_nested_view_from_buffer_copy                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                   | test_nested_view_from_buffer_copy_oversized_tail                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                   | test_nested_view_from_buffer_copy_packed                                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                            | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                            | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                            | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_dtypes                                                                        |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_cases                                                                         |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_non_contiguous                                                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_argument_errors                                                               |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_rejects_bool_arguments                                                        |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_ascend_paths                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_ascend_sparse_group_fallback                                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_ascend_bfloat16_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                                  | test_normed_cumsum                                                                                |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                                  | test_normed_cumsum_output_is_normalized                                                           |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                      | test_ones_like                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                      | test_ones_like_empty                                                                              |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                       | test__pad_enum_constant                                                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                       | test__pad_enum_reflect                                                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                       | test__pad_enum_replicate                                                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                       | test__pad_enum_circular                                                                           |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                     | test_pin_memory                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                     | test_pin_memory_registered_on_composite_key                                                       |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                     | test_pin_memory_preserves_already_pinned_storage                                                  |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_zero_gradient_ownership                                                                      |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_zero_gradient_is_dense_writable_and_fresh                                                    |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_input_value_mutation_does_not_invalidate_zero_derivative                                     |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_inference_has_no_backward_plan_or_saved_input                                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                               | test_zero_backward_active_backend_stream                                                          |      1 |      0 |       0 |        1 |
| tests/test_prelu.py                                          | test_prelu                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_float_default_range                                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_integer_default_range                                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_bool_default_range                                                                    |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_float_bounded                                                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_integer_bounded                                                                       |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_float_to_only                                                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_covers_every_value_of_small_interval                                                  |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_matches_reference_moments                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_float_endpoints_are_rounded                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_int32_full_int32_interval                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_int64_wide_interval                                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_int64_full_int64_interval                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_rejects_inverted_interval                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_rejects_out_of_bounds_interval                                                        |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_empty_tensor_is_a_no_op                                                               |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_non_contiguous_tensor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_tail_shapes                                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_consecutive_calls_advance_generator                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_wide_interval_consecutive_calls_advance_generator                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_uses_the_supplied_generator                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_from_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_from_without_to                                                                       |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_to_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                        | test_random_to_integer                                                                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                      | test_reflection_pad1d_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_relu6_.py                                         | test_relu6_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                     | test_replication_pad3d_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                     | test_replication_pad3d_backward_rejects_mismatched_leading_shape                                  |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_pitched_rows                                                                        |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_compact_fallback                                                                    |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_ascend_core_dim_boundary                                                            |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_ascend_core_dim_capped                                                              |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_ascend_small_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_ascend_review_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_ascend_review_weight_gradient                                                       |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_operator_contract_rms_norm_forward                                                           |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_review_rms_norm_default_eps_public                                                           |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_review_rms_norm_prelaunch_shape_guard                                                        |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_review_rms_norm_empty_public_default                                                         |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_negative_view                                                                       |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_backward_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_backward_nondefault_axes_and_partial_tiles                                             |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_invalid_integer_dims_error                                                             |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_backward_negative_view                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_spec_grid                                                                              |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_dims_high_rank                                                                         |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                          | test_rot90_dims_general                                                                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                    | test_rrelu_with_noise_functional                                                                  |      1 |      0 |       0 |        1 |
| tests/test_scalar_tensor.py                                  | test_scalar_tensor                                                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_prod_launch_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce                                                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_high_dim                                                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce__high_dim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_out_high_dim                                                                  |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_high_dim_active_prefix                                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce__high_dim_active_prefix                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_out_high_dim_active_prefix                                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_5d_canonical_gate                                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_empty                                                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce__empty                                                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_out_empty                                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_high_contention                                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_nan                                                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_prod_nan                                                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_invalid_reduce                                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_invalid_dim                                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_out_dtype_mismatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_prod_partial_blocks                                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_inplace_prod_partial_blocks                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_out_prod_partial_blocks                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_two_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                           | test_set_source_tensor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                           | test_set_source_tensor_storage_offset                                                             |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                           | test_set_default                                                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                     |      0 |      1 |       0 |        1 |
| tests/core/test_dynamic_override.py                          | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename       |      0 |      1 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_large_argument_autograd                                                         |      0 |      1 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_dispatch_uses_gems_kernel                                                       |      0 |      1 |       0 |        1 |
| tests/test_cos.py                                            | test_cos_backward_forward_only_override_keeps_aten_autograd                                       |      0 |      1 |       0 |        1 |
| tests/flagtune/test_pretune.py                               | test_report_conversion_requires_platform_identity                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_environment_snapshot_records_model_resolution_controls                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mul_shape_loader_aligns_optional_rhs_before_count                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mul_keeps_legacy_contract_dispatch                                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_route_platform_matches_default_manifest_catalog                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mm_executor_resolves_route_before_tuner_lookup                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_worker_routes_actual_tensors_once_before_binding                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_hopper_atomic_splitk_is_a_model_route                                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_operator_yaml_rejects_device_placement_policy                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_operator_yaml_rejects_arbitrary_invocation                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_shared_safe_references_cover_fields_shapes_and_invoke_args                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_shared_safe_references_reject_forward_dependencies_and_calls                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_operator_yaml_rejects_unknown_identity_namespace                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_public_operator_resolution_reports_missing_callable                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_load_new_shape_spec_with_optional_count                                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_load_legacy_shape_desc_without_count                                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_shape_validation_is_strict                                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_variant_resolution_follows_public_mm_priority                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mm_variant_filter_is_deferred_until_tensor_routing                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_mm_parent_percentage_limit_applies_to_raw_recipes                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_percentage_shape_limit_rejects_zero_resolved_shapes                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_max_shapes_parser_accepts_counts_and_percentages                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_max_shapes_parser_rejects_invalid_limits                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_count_sort_requires_count                                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_random_sort_is_reproducible                                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_cli_defaults_and_sort_parser                                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_merge_sqlite_shards_preserves_existing_rows                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_worker_success_and_failure_rows_use_platform_key                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_generic_scheduler_prepares_cases_from_operator_yaml                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_public_batch_api_returns_input_order_and_fail_fast_state                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                               | test_sqlite_url_classification                                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py       | test_nnpack_spatial_convolution_backward_bias_only                                                |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py       | test_nnpack_spatial_convolution_weight_grad_cancellation                                          |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                          | test_acosh__fp8                                                                                   |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                          | test_acosh_backward_fused_kernel_count                                                            |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_backward_registered_dispatch                                                   |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_fused_forward_kernel_count                                                     |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                          | test_acosh_inplace_backward_fused_kernel_count                                                    |      0 |      0 |       1 |        1 |
| tests/test_addr.py                                           | test_addr_backward_fused_kernel_count                                                             |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_stats.py                               | test_batch_norm_stats_empty                                                                       |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_accuracy_conv_transpose2d_supported                                                          |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_accuracy_conv_transpose2d_extended_parameters                                                |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_invalid_groups_raise                                                        |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_invalid_arguments_raise                                                     |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_unsupported_dtype_raise                                                     |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_unbatched_3d_matches_pytorch                                                |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                               | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                                         |      0 |      0 |       1 |        1 |
| tests/test_cos.py                                            | test_cos_backward_fp64_keeps_double_precision                                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_accuracy                                                                           |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_accuracy_no_bias                                                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_projection                                                                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_training                                                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_state                                                                      |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_eval                                                                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dropout_applied                                                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_cy_shape                                                                           |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_lstm_no_cx                                                                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_weight_buf                                                                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_packed                                                                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_packed_bidirectional                                                               |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_dispatch                                                                           |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn.py                                      | test_cudnn_rnn_deterministic                                                                      |      0 |      0 |       1 |        1 |
| tests/test_dot_backward.py                                   | test_dot_backward_large_bf16_scalar_in_place_update                                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_sparse_backward.py                      | test_embedding_sparse_backward                                                                    |      0 |      0 |       1 |        1 |
| tests/test_erf.py                                            | test_special_erf_float8                                                                           |      0 |      0 |       1 |        1 |
| tests/test_exponential_.py                                   | test_exponential_race_matches_categorical                                                         |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn                                                                                   |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn_complex32                                                                         |      0 |      0 |       1 |        1 |
| tests/test_fft_irfftn.py                                     | test_fft_irfftn_complex128                                                                        |      0 |      0 |       1 |        1 |
| tests/test_heaviside_.py                                     | test_heaviside__unsupported_dtype                                                                 |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                   | test_evas_index_select_long_row_grid                                                              |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                   | test_index_select_does_not_iterate_indices                                                        |      0 |      0 |       1 |        1 |
| tests/test_index_select.py                                   | test_scalar_index_and_dynamic_graph                                                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross.py                                   | test_linalg_cross_conjugated_view                                                                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                                  | test_linalg_vander_complex                                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                                  | test_linalg_vander_with_N_complex                                                                 |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                          | test_log1p_float8                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                          | test_log1p_backward_fused_kernel_count                                                            |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_evas_masked_scatter_capture_bounds                                                           |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                 | test_masked_scatter_musa_short_source_preserves_destination                                       |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_strided_other                                                                      |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                      | test_matmuladd_strided_input                                                                      |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_channels_last_3d                                                |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                            | test_accuracy_max_pool3d_backward_float64                                                         |      0 |      0 |       1 |        1 |
| tests/test_mode.py                                           | test_mode_backward_large_tile_grid                                                                |      0 |      0 |       1 |        1 |
| tests/test_multi_margin_loss.py                              | test_multi_margin_loss_hygon_reduced_routes                                                       |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                            | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                            | test_nan_to_num_fp64_preserves_large_finite_and_tiny_gradients                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                            | test_nan_to_num_complex_autograd_matches_native_rejection                                         |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                     | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                     | test_hw1_fixed_seed_fp64_derivative                                                               |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                     | test_hw1_nearly_constant_groups                                                                   |      0 |      0 |       1 |        1 |
| tests/test_nested_view_from_buffer_copy.py                   | test_nested_view_from_buffer_copy_packed_backward                                                 |      0 |      0 |       1 |        1 |
| tests/test_nested_view_from_buffer_copy.py                   | test_nested_view_from_buffer_copy_packed_complex                                                  |      0 |      0 |       1 |        1 |
| tests/test_nested_view_from_buffer_copy.py                   | test_nested_view_from_buffer_copy_non_partition_mutation                                          |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_backward.py                            | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_cuda_complex                                                                  |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                 | test_nonzero_static_cuda_paths                                                                    |      0 |      0 |       1 |        1 |
| tests/test_pin_memory.py                                     | test_pin_memory_musa_input_ids                                                                    |      0 |      0 |       1 |        1 |
| tests/test_poisson_backward.py                               | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_random_.py                                        | test_random_float64_default_range                                                                 |      0 |      0 |       1 |        1 |
| tests/test_rms_norm.py                                       | test_rms_norm_empty_rows                                                                          |      0 |      0 |       1 |        1 |
| tests/test_rms_norm.py                                       | test_operator_contract_rms_norm_crosses_int32_element_offset                                      |      0 |      0 |       1 |        1 |
| tests/test_rot90.py                                          | test_rot90_backward_single_kernel                                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                           | test_scaled_grouped_mm_v2                                                                         |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                           | test_scaled_grouped_mm_v2_tensor_wise                                                             |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                           | test_scaled_grouped_mm_v2_out_dtype_default                                                       |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                           | test_scaled_grouped_mm_v2_use_fast_accum                                                          |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                           | test_scaled_grouped_mm_v2_rejects_bias                                                            |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                           | test_scaled_grouped_mm_v2_matches_native                                                          |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_inplace_extrema_special_values                                                |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_sum_contention                                                                |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                             | test_scatter_reduce_amin_nan_layout                                                               |      0 |      0 |       1 |        1 |
| TOTAL                                                        |                                                                                                   |    598 |      5 |     120 |      723 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_sin.py                                    | test_sin                                                                 |      1 |       0 |        1 |
| tests/test_sin.py                                    | test_sin_                                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet                                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_near_singular_scaled                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_scaled_identity                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_singular                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_1x1                                                         |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_matrix                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_batch                                                 |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_multi_dim_batch                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_nan_inf                                                     |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_invalid_inputs                                              |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_backward                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_batched_backward                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_identity                                                    |      1 |       0 |        1 |
| tests/test_soft_margin_loss.py                       | test_soft_margin_loss                                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward                                               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_matches_native_autograd                       |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_broadcast                                     |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_expanded_grad                                 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_large_vector_bias                             |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_needs_input_grad                              |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_zero_scalars                                  |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_dispatch                                      |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_empty_pattern                                 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_inference_unchanged                           |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe                                            |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_hybrid                                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_skips_index_validation                     |      1 |       0 |        1 |
| tests/test_special_entr.py                           | test_special_entr                                                        |      1 |       0 |        1 |
| tests/test_special_i0.py                             | test_special_i0                                                          |      1 |       0 |        1 |
| tests/test_special_i0.py                             | test_special_i0_out                                                      |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p                                                       |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_non_tensor                                            |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out                                                   |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_negative                                              |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_nan_inf                                               |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out_value_ranges                                      |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out_small_int                                         |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out_special_values                                    |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out_params                                            |      1 |       0 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out_broadcast                                         |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_small_int                                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_out                                      |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_out_rejects_integral_out                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_zero_pole                                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_value_ranges                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_int_grid                                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_positive_grids                           |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_scalar_params                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_out_grid                                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_out_zero_pole                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_noncontiguous                            |      1 |       0 |        1 |
| tests/test_special_spherical_bessel_j0.py            | test_special_spherical_bessel_j0                                         |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt                                                                |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_                                                               |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward                                                       |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_layout                                                |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_special_values                                        |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_saved_result_version                                  |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_backward_cpu_during_dispatch                                   |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_leading_axis_uneven_partials                                    |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std                                                                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_operator_contract_std_cancellation_and_correction                   |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_constant_non_power_of_two_count                                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_welford_empty_partial_identity                                  |      1 |       0 |        1 |
| tests/test_std.py                                    | test_operator_contract_std_empty_and_scalar                              |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_normalizes_dims                                                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_host_rejects_invalid_dims                                       |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_host_rejects_unsupported_dtype                                  |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_preserves_nonfinite_variance_for_dim_correction                 |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_scalar_explicit_dim                                             |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_backward_scalar_explicit_dim                                    |      1 |       0 |        1 |
| tests/test_std.py                                    | test_std_backward_real_degenerate_dof                                    |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes                                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_negative_dims                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_scalar_and_empty                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_storage_offset_preserved                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_shares_storage                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_autograd                                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_invalid_axes                                               |      1 |       0 |        1 |
| tests/test_swapaxes.py                               | test_swapaxes_dispatch_reaches_gems_impl                                 |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward                                                       |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_repeated_indices                                      |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_negative_indices                                      |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_backward_needs_input_grad                                      |      1 |       0 |        1 |
| tests/test_take_backward.py                          | test_take_torch_dispatch_and_cpu_isolation                               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward                              |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic               |      1 |       0 |        1 |
| tests/test_topk.py                                   | test_topk_ascend_dsa                                                     |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_basic                                                     |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_with_reduction                                            |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_broadcast                                                 |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_large_reduction                                           |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_out                                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_regressions                                      |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_value_ranges                                            |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_negative_dim                                            |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_non_contiguous                                          |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_zero_numel_dim                                          |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_one_dim_to_zero_dim                                     |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_zero_dim_raises                                         |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_out_of_range_dim_raises                                 |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_result_independence                                     |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_dim_meaningful_shape                                    |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy                                                         |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_low_precision                                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_default_dim                                             |      1 |       0 |        1 |
| tests/test_unique.py                                 | test_unique2                                                             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa                                              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_downsampling                                 |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_non_contiguous                               |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa.py                 | test_upsample_bilinear2d_aa_empty_and_singleton                          |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward_with_scales                             |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py            | test_upsample_nearest3d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander                                                              |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int                                                          |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int64_large                                                  |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_values                                              |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_zero_n                                                       |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_n                                                   |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_invalid_rank                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_output_dtype                                                 |      1 |       0 |        1 |
| tests/test_xor.py                                    | test_xor                                                                 |      1 |       0 |        1 |
| tests/test_xor.py                                    | test_xor_scalar                                                          |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_complex                                                     |      0 |       1 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large                                                       |      0 |       1 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large_1025                                                  |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_single_kernel_attribution                     |      0 |       1 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_dtype                                      |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai                                                     |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_small_int                                           |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_rejects_fp8                                         |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_out                                                 |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_out_small_int                                       |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_out_rejects_fp8                                     |      0 |       1 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_float8                                                |      0 |       1 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_small_values                                          |      0 |       1 |        1 |
| tests/test_special_log1p.py                          | test_special_log1p_out_float8                                            |      0 |       1 |        1 |
| tests/test_special_modified_bessel_k1.py             | test_special_modified_bessel_k1_float8                                   |      0 |       1 |        1 |
| tests/test_std.py                                    | test_operator_contract_std_strided_fp64                                  |      0 |       1 |        1 |
| tests/test_std.py                                    | test_enflame_std_centered_native_paths                                   |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk                                                                |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_chunk_merge                                                    |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_spaced_winners                                                 |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_3d_lastdim                                                     |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_non_contiguous_input                                           |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_radix_tle_large_fp32_k256_correctness                          |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_thead_topk_runtime_width                                            |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_platform_topk                                                       |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_platform_topk_compiled_graph                                        |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_mthreads_topk_aten_registration                                     |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_gfx938_bf16_topk_graph                                              |      0 |       1 |        1 |
| tests/test_topk.py                                   | test_topk_nan_handling                                                   |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_basic                                            |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_reduction                                        |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_expand_broadcast                                 |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_expand_rounding                                  |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_noncontiguous_and_selective                      |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_registered_dispatch                              |      0 |       1 |        1 |
| tests/test_trilinear.py                              | test_trilinear_backward_fused_kernel_count                               |      0 |       1 |        1 |
| tests/test_vander.py                                 | test_vander_fp64                                                         |      0 |       1 |        1 |
| tests/test_vander.py                                 | test_vander_complex                                                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy                                          |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_dtype_mapping                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_values                                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_noncontiguous                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_transposed                               |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_high_rank_noncontiguous                  |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_expanded                                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_storage_offset                           |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_1d_strided                               |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_independent_storage                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_conj                                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_empty                                    |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_zero_dim                                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_error_paths                              |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    138 |      52 |      190 |
