|                         filepath                          |                                             function                                              | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                       | test_override_call_count_snapshots_and_all_skip_restore                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_basic_override                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_multiple_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_restore_single_op                                                      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_restore_all                                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_context_manager                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_list_overrides                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_from_file                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_batch_from_files                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_nonexistent_file                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_missing_function                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_restore_without_override                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_operator_with_kwargs                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_concurrent_registries                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestDynamicOpOverride.test_override_special_ops                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_parse_override_spec_colon                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_parse_override_spec_equals                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_parse_override_spec_invalid                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_load_override_config_yaml                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_load_override_config_json                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestCLIOverride.test_load_override_config_missing_file                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestIntegrationScenarios.test_ab_testing_scenario                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestIntegrationScenarios.test_progressive_override                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_override_option_registered                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_override_applied_through_cli                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_override_config_file_applied_through_cli                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_no_override_leaves_default_implementation                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestPytestIntegration.test_missing_operator_is_available_during_collection                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_kunlunxin_python_shim_override_only_for_cudnn_batch_norm |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_computes_requested_metrics_and_preserves_duplicate_shapes                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_reads_v2_rows_and_rounds_only_serialized_metrics                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_private_rows_map_platform_key_to_public_model_column                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_v3_requires_identical_benchmark_protocols                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_v3_protocol_is_preserved_in_comparison_output                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_rejects_ambiguous_or_incompatible_source_rows                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_keeps_invalid_measurements_but_omits_derived_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_cli_writes_baseline_and_ours_columns                                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_rejects_cross_platform_comparison                                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_comparison_requires_platform_identity                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                    | test_rejects_different_workload_dimension_schemas                                                 |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                           | test_addmm_activation                                                                             |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                           | test_addmm_activation_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test__resize_output_.py                             | test_resize_output_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__non_contiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute_byte                                                                                |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__byte                                                                               |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__value_ranges                                                                       |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__value_ranges_in_place_contract                                                     |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__non_contiguous_value_ranges                                                        |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__expanded_input                                                                     |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__zero_numel                                                                         |      1 |      0 |       0 |        1 |
| tests/test_absolute.py                                    | test_absolute__zero_dim                                                                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d_backward.py                | test_adaptive_avg_pool2d_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                                    | test_add_relu                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_add_relu.py                                    | test_add_relu_alpha                                                                               |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_beta_zero_ignores_bias                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_vector_bias_shapes                                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_scalar_bias                                                                            |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_padded_vector_bias                                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_out_beta_zero_ignores_bias                                                             |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_out_vector_bias_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_out_noncontiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_broadcast_bias                                                                         |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_dtype_fp32_accum                                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_dtype_beta_zero_ignores_bias                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_dtype_out_fp32_accum                                                                   |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_dtype_out_beta_zero_ignores_bias                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_large_matrix                                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_large_matrix_alpha_beta                                                                |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_small_square_large                                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_out_large_matrix                                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_bounded_workspace                                                                      |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_fallback_autotuning                                                                    |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_ascend_beta_cache_transitions                                                          |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_ascend_review_empty                                                                    |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_ascend_review_out_resize                                                               |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_ascend_review_beta_zero                                                                |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_ascend_review_out_validation                                                           |      1 |      0 |       0 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_preserves_forward_view_semantics                                              |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_metadata                                                                          |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_mutation_propagates                                                               |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_metadata_layouts                                                                  |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_expanded_input                                                                    |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_zero_numel                                                                        |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_zero_dim                                                                          |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_storage_offset                                                                    |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_mutation_propagates_layouts                                                       |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_view_non_contiguous                                                                    |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                  | test_and_scalar_bool                                                                              |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                  | test_and_scalar_int                                                                               |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                  | test_and_scalar_dtype_boundary_scalars                                                            |      1 |      0 |       0 |        1 |
| tests/test_and_scalar.py                                  | test_and_scalar_uniform_input                                                                     |      1 |      0 |       0 |        1 |
| tests/test_arccosh_.py                                    | test_arccosh_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                    | test_argwhere                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                    | test_argwhere_edge_shapes                                                                         |      1 |      0 |       0 |        1 |
| tests/test_argwhere.py                                    | test_argwhere_special_inputs                                                                      |      1 |      0 |       0 |        1 |
| tests/test_assert_async.py                                | test_assert_async                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                    | test_attention_mask_broadcast_gqa                                                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                            | test_batch_norm_elemt                                                                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_bernoulli_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_bernoulli_zero_vjp_does_not_read_upstream                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                          | test_bitwise_and_scalar                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                          | test_bitwise_and_scalar_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                           | test_bitwise_or_tensor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                           | test_bitwise_or_tensor_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_dimensions                                                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out_empty_dimensions                                                                     |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_dimensions_reject_mismatch                                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_inner_dimension                                                                    |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out_preserves_selected_storage                                                           |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_rejects_out_of_incompatible_dtype                                                        |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_launch_grid_above_z_limit                                                                |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_preserves_backend_keyword_arguments                                                      |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_expanded_output                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_strided                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_autograd                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_ceil_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_zero_backward_results_are_independent                                                        |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_zero_backward_accumulates_into_existing_leaf_grad                                            |      1 |      0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_zero_backward_cached_launch_uses_forward_stream                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_layouts                                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_batch_strides                                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip                                                                                |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_low_precision                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip__low_precision                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_value_ranges                                                                   |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip__value_ranges                                                                  |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_value_ranges_byte                                                              |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_scalar_conversion                                                              |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_dtype_extremes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_nan_propagation                                                                |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_int_bool                                                                        |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_row_order                                                                       |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_nan_inf                                                                         |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_default_arguments                                                               |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_rejects_negative_r                                                              |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                | test_combinations_rejects_non_1d                                                                  |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                    | test_constant_pad_nd_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                    | test_constant_pad_nd_backward_reference_grad_values                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                    | test_conv_tbc                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                    | test_conv_tbc_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_layout                                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_empty_batch                                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_empty_channel                                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_invalid                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_deterministic                                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_large_reduction                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_out_strided                                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_out_input_alias                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_invalid_tensors                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_spatial_boundaries                                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_channel_tiles                                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_large_dilation                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_fresh_buffers                                                           |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_byte                                                                                |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_value_ranges                                                                        |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_out_value_ranges                                                                    |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign__value_ranges                                                                       |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_params                                                                              |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_out_params                                                                          |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign__params                                                                             |      1 |      0 |       0 |        1 |
| tests/test_copysign.py                                    | test_copysign_broadcast                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_default_dim                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_noncontiguous_input_and_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                       | test_cross_rejects_different_input_ranks                                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                   | test_cudnn_batch_norm_backward_multi_tile                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_dtype                                                                                |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_low_precision_multitile                                                              |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace                                                                              |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace_long_row_int16                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace_low_precision_multitile                                                      |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace_non_contiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace_non_contiguous_tile_boundary                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace_dtype_mismatch                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_inplace_bool_unsupported                                                             |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                     | test_cumprod_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy                                                                         |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_non_contiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_empty                                                                   |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_empty_non_contiguous                                                    |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_zero_dim                                                                |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_single_element                                                          |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_autograd_contract                                                       |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_dispatch_stability                                                      |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_neg_view                                                                |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                     | test_digamma                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                     | test_digamma_byte                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                     | test_digamma_int_rejects_inplace                                                                  |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                     | test_digamma_value_ranges                                                                         |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                     | test_digamma_params                                                                               |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                     | test_digamma_broadcast                                                                            |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward_functional                                                                      |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward_negative_denominator                                                            |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward_broadcast                                                                       |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward_zero_denominator                                                                |      1 |      0 |       0 |        1 |
| tests/test_div_backward.py                                | test_div_backward_use_gems_entry                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                   | test_dunder_or                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                   | test_dunder_or_scalar                                                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_dynamic                                            |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_sum_only                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_cached_runtime_shape                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py   | test_embedding_bag_per_sample_weights_backward_negative_views                                     |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_integer_precision                                                                         |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_integer_precision                                                                  |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_float_scalar                                                                       |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_range                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_broadcast                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_special_values                                                                            |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_range                                                                              |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_wrapped_number                                                                     |      1 |      0 |       0 |        1 |
| tests/test_eq.py                                          | test_eq_scalar_special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                 | test_expand_copy                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                 | test_expand_copy_same_shape                                                                       |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                 | test_expand_copy_spec_targets                                                                     |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                 | test_expand_copy_empty_target                                                                     |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                 | test_expand_copy_rejects_invalid_targets                                                          |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                 | test_expand_copy_noncontiguous_input                                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py            | test_accuracy_fake_quantize_per_channel_affine                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py            | test_accuracy_fake_quantize_per_channel_affine_multi_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py            | test_accuracy_fake_quantize_per_channel_affine_half_to_even                                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py            | test_accuracy_fake_quantize_per_channel_affine_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout_                                                                       |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__identity                                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__p_one_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__p_one_strided                                                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__empty_returns_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__invalid_probability                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                      | test_feature_alpha_dropout__requires_two_dimensions                                               |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_flash_attention_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_flash_attention_backward_dim_sweep                                                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_flash_attention_backward_cpu_oracle                                                          |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_flash_attention_backward_saved_state_arithmetic_range                                        |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_flash_attention_backward_empty_gems_cpu_oracle                                               |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_scaled_dot_product_cudnn_attention_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_efficient_attention_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_scaled_dot_product_efficient_attention_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                    | test_scaled_dot_product_flash_attention_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_with_nan                                                                                |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_range                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_broadcast                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_nan_injection_grid                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_special_values                                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_range                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_broadcast                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_out_strided                                                                             |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                        | test_fmax_empty_and_zero_dim                                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                 | test_sign_special_values                                                                          |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_float                                                                 |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_duplicate                                                             |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_int                                                                   |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_edge                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_negative_dim                                                          |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_scalar                                                                |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                      | test_gather_sparse_backward_scalar_paths                                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal                                                                                |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar                                                                         |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar_byte                                                                    |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__byte                                                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__byte_scalar                                                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar_                                                                        |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__byte                                                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__float_range                                                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_range                                                                     |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__float_scalar_params                                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_scalar_params                                                             |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__same_value_extremes                                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__float_range                                                            |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal_scalar__int_range                                                              |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                               | test_greater_equal__int_scalar_float_wrap                                                         |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                         | test_gru_data                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid__non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid__special_values                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                 | test_hardsigmoid_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_same_tensors                                                         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_tensors_same_shape                                         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_view_of_same_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_as_strided_views                                                     |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_dtypes                                                     |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_different_shapes_different_storages                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_empty_tensors                                                        |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_non_contiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_chunk_views                                                          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_dtype_sweep                                                          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                      | test__has_same_storage_numel_dispatch_stability                                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors                                                                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_weighted                                                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density                                                         |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_weighted                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_non_uniform_bins                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins                                                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins_multidim                                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_many_bins_density_weighted                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_higher_dim_input                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_outliers                                                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_boundary_edges                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_dims                                                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_weighted                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_resize                                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_dtype_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_out_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                      | test_hypot_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                            | test_igammac_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__acc_false                                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__acc_true                                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__unsafe_param                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__unsafe_duplicate_accumulate                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__error_all_none                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__mixed_none_indices                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__empty_selection_noop                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__negative_index_wraps                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test__index_put_impl__half_accumulate_duplicates                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test_index_put_cpu_scalar_mask_cast                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test_index_put_scalar_integer_row                                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                             | test_ascend_index_put_invalid_update_preserves_destination                                        |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_gems_route                                                                            |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_gems_route                                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_int32_overflow                                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_int32_overflow                                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_observes_mat2_inplace_updates                                                         |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_observes_inference_mat2_inplace_updates                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_does_not_reuse_packed_mat2_for_distinct_alias                                         |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_noncontiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_k_zero                                                                            |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_invalid_inputs                                                                        |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_mixed_input_devices                                                                   |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                      | test_int_mm_out_validation                                                                        |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                     | test_isclose                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                        | test_ixor                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                        | test_ixor_scalar                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_le.py                                          | test_le                                                                                           |      1 |      0 |       0 |        1 |
| tests/test_le.py                                          | test_le_scalar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_le.py                                          | test_le_backward_non_differentiable                                                               |      1 |      0 |       0 |        1 |
| tests/test_le.py                                          | test_le_backward__non_differentiable                                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma.py                                      | test_lgamma                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lgamma.py                                      | test_lgamma_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lgamma.py                                      | test_lgamma_backward                                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_cond.py                                 | test_linalg_cond                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cond.py                                 | test_linalg_cond_with_p                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cond.py                                 | test_linalg_cond_svd                                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_cond.py                                 | test_linalg_cond_batched_and_extended                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cond.py                                 | test_linalg_cond_noncontiguous_and_readonly                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_cond.py                                 | test_linalg_cond_edge_cases                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                      | test_linalg_inv_ex_backward                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                      | test_linalg_inv_ex_backward_single_element                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                      | test_linalg_inv_ex_backward_noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                      | test_linalg_inv_ex_backward_uses_autograd_function                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                      | test_linalg_inv_ex_backward_requires_grad_mode                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex_backward.py                      | test_linalg_inv_ex_backward_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                         | test_linalg_lu_factor_ex                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                         | test_linalg_lu_factor_ex_check_errors                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                         | test_linalg_lu_factor_ex_singular                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                         | test_linalg_lu_factor_ex_zero_pivot                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                         | test_linalg_lu_factor_ex_check_errors_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                         | test_linalg_lu_factor_ex_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_noncontiguous_and_lower_triangle                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_invalid_input                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                         | test_linalg_matrix_sqrth_out_resize                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind2                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind1                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_spd                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_zero_diagonal_pivot                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_blocked_path                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind3                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_ind1_higher_dim                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_singular                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_out                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_positive_ind                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_invalid_input                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_non_spd_blocked_path                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_blocked_path_singular                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_input_not_mutated                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_out_overwrites_and_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_permutation_4x4                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_degenerate_leading_block                                                    |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_empty                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_int_promotes_to_float                                                                  |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                       | test_log10_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_out_noncontiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_contiguous_buffer                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_out_contiguous_buffer                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_backward.py                        | test_log_sigmoid_backward_via_autograd                                                            |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                 | test_logical_not                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                 | test_logical_not_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                 | test_logical_not__value_ranges                                                                    |      1 |      0 |       0 |        1 |
| tests/test_masked_scale.py                                | test_masked_scale                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_matmul_bias_activation.py                      | test_matmul_bias_activation                                                                       |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d.py                                  | test_max_pool3d                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d.py                                  | test_max_pool3d_autograd                                                                          |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm.py                           | test_miopen_batch_norm                                                                            |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm.py                           | test_miopen_batch_norm_eval                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_mm_w8a8_int8_strides                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_scaled_empty_bias                                                                            |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_tensor_scales_without_bias                                                                   |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_prequantized                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_long_k_overflow                                                                              |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_mixed_scales                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_graph_updates                                                                                |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_invalid                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss                                                                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_forward_backward_consistency                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_out_variants                                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_empty_batch                                                                |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_unbatched_none_is_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_noncontiguous_inputs                                                       |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_rejects_invalid_reduction                                                  |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_rejects_invalid_p                                                          |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_validates_shapes_and_dtypes                                                |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_requires_vector_target_for_2d_input                                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_requires_vector_weight                                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_out_of_bounds_target_in_subprocess                                         |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_backward_out_of_bounds_target_in_subprocess                                |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                         | test_negative_bit_incoming_gradient                                                               |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_groupnorm_padded_batches                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                  | test_disabled_outputs_launch_no_unused_kernel                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_basic                                              |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_int64_sizes                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths                             |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_zero_components                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_int32_truncation                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read                            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_dtype_error                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_dim_error                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor                           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py   | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                | test_nested_view_from_buffer_copy                                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                | test_nested_view_from_buffer_copy_oversized_tail                                                  |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_dtypes                                                                        |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cases                                                                         |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_non_contiguous                                                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_argument_errors                                                               |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_rejects_bool_arguments                                                        |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_paths                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_sparse_group_fallback                                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_ascend_bfloat16_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum                                                                                |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum_output_is_normalized                                                           |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like_empty                                                                              |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_constant                                                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_reflect                                                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_replicate                                                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                                    | test__pad_enum_circular                                                                           |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory_registered_on_composite_key                                                       |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory_preserves_already_pinned_storage                                                  |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_zero_gradient_ownership                                                                      |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_zero_gradient_is_dense_writable_and_fresh                                                    |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_input_value_mutation_does_not_invalidate_zero_derivative                                     |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_inference_has_no_backward_plan_or_saved_input                                                |      1 |      0 |       0 |        1 |
| tests/test_poisson_backward.py                            | test_zero_backward_active_backend_stream                                                          |      1 |      0 |       0 |        1 |
| tests/test_prelu.py                                       | test_prelu                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_default_range                                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_integer_default_range                                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_bool_default_range                                                                    |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_bounded                                                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_integer_bounded                                                                       |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_to_only                                                                         |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_covers_every_value_of_small_interval                                                  |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_matches_reference_moments                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_float_endpoints_are_rounded                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_int32_full_int32_interval                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_int64_wide_interval                                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_int64_full_int64_interval                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_rejects_inverted_interval                                                             |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_rejects_out_of_bounds_interval                                                        |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_empty_tensor_is_a_no_op                                                               |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_non_contiguous_tensor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_tail_shapes                                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_consecutive_calls_advance_generator                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_wide_interval_consecutive_calls_advance_generator                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_uses_the_supplied_generator                                                           |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_from_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_from_without_to                                                                       |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_to_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                     | test_random_to_integer                                                                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                   | test_reflection_pad1d_backward                                                                    |      1 |      0 |       0 |        1 |
| tests/test_relu6_.py                                      | test_relu6_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                  | test_replication_pad3d_backward_rejects_mismatched_leading_shape                                  |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_pitched_rows                                                                        |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_compact_fallback                                                                    |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_core_dim_boundary                                                            |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_core_dim_capped                                                              |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_small_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_review_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_ascend_review_weight_gradient                                                       |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_operator_contract_rms_norm_forward                                                           |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_review_rms_norm_default_eps_public                                                           |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_review_rms_norm_prelaunch_shape_guard                                                        |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_review_rms_norm_empty_public_default                                                         |      1 |      0 |       0 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_negative_view                                                                       |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_backward_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_backward_nondefault_axes_and_partial_tiles                                             |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_invalid_integer_dims_error                                                             |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_backward_negative_view                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_spec_grid                                                                              |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_dims_high_rank                                                                         |      1 |      0 |       0 |        1 |
| tests/test_rot90.py                                       | test_rot90_dims_general                                                                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                 | test_rrelu_with_noise_functional                                                                  |      1 |      0 |       0 |        1 |
| tests/test_scalar_tensor.py                               | test_scalar_tensor                                                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_prod_launch_boundary                                                          |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce                                                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_high_dim                                                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce__high_dim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_high_dim                                                                  |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_high_dim_active_prefix                                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce__high_dim_active_prefix                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_high_dim_active_prefix                                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_5d_canonical_gate                                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_empty                                                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce__empty                                                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_empty                                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_high_contention                                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_nan                                                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_prod_nan                                                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_invalid_reduce                                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_invalid_dim                                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_dtype_mismatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_prod_partial_blocks                                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_inplace_prod_partial_blocks                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_out_prod_partial_blocks                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_two_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                        | test_set_source_tensor                                                                            |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                        | test_set_source_tensor_storage_offset                                                             |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                        | test_set_default                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                         | test_sin                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                         | test_sin_                                                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                     |      0 |      1 |       0 |        1 |
| tests/core/test_dynamic_override.py                       | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override          |      0 |      1 |       0 |        1 |
| tests/flagtune/test_pretune.py                            | test_report_conversion_requires_platform_identity                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_environment_snapshot_records_model_resolution_controls                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_shape_loader_aligns_optional_rhs_before_count                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mul_keeps_legacy_contract_dispatch                                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_route_platform_matches_default_manifest_catalog                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_executor_resolves_route_before_tuner_lookup                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_worker_routes_actual_tensors_once_before_binding                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_hopper_atomic_splitk_is_a_model_route                                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_rejects_device_placement_policy                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_rejects_arbitrary_invocation                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_shared_safe_references_cover_fields_shapes_and_invoke_args                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_shared_safe_references_reject_forward_dependencies_and_calls                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_operator_yaml_rejects_unknown_identity_namespace                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_public_operator_resolution_reports_missing_callable                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_load_new_shape_spec_with_optional_count                                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_load_legacy_shape_desc_without_count                                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_shape_validation_is_strict                                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_variant_resolution_follows_public_mm_priority                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_variant_filter_is_deferred_until_tensor_routing                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_mm_parent_percentage_limit_applies_to_raw_recipes                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_percentage_shape_limit_rejects_zero_resolved_shapes                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_max_shapes_parser_accepts_counts_and_percentages                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_max_shapes_parser_rejects_invalid_limits                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_count_sort_requires_count                                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_random_sort_is_reproducible                                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_cli_defaults_and_sort_parser                                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_merge_sqlite_shards_preserves_existing_rows                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_worker_success_and_failure_rows_use_platform_key                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_generic_scheduler_prepares_cases_from_operator_yaml                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_public_batch_api_returns_input_order_and_fail_fast_state                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                            | test_sqlite_url_classification                                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_kl3                                                             |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_dispatch_kl3                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_strided_kl3                                                     |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_short_mask_kl3                                                  |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_sparse_semi_structured_apply_kl3.py  | test_sparse_semi_structured_apply_device_mismatch_kl3                                             |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_mthreads_specialized_beta_zero_ignores_bias                                            |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward                                                                               |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward_broadcast_bias                                                                |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward_single_input                                                                  |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward_noncontiguous                                                                 |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward_fused_kernel_count                                                            |      0 |      0 |       1 |        1 |
| tests/test_addmm.py                                       | test_addmm_backward_fp64                                                                          |      0 |      0 |       1 |        1 |
| tests/test_alias.py                                       | test_alias_backward_single_kernel                                                                 |      0 |      0 |       1 |        1 |
| tests/test_attention_mask_broadcast.py                    | test_attention_mask_broadcast                                                                     |      0 |      0 |       1 |        1 |
| tests/test_attention_mask_broadcast.py                    | test_attention_mask_broadcast_graph                                                               |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward.py                          | test_backward_uses_gems_compute                                                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_panel_cancellation                                                      |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_graph                                                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_layouts                                                                 |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_large_stride                                                                    |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_dispatch_graph                                                                  |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_empty_channel                                                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_mthreads_bmm_large_batch_routes_to_flattened_fma                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_hopper_attention_product                                                                     |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_hopper_shared_projection                                                                     |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                         | test_bmm_large_batch_stride                                                                       |      0 |      0 |       1 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_layout                                                                     |      0 |      0 |       1 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_noncontiguous_grad                                                         |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip_fp8                                                                            |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                        | test_accuracy_clip__fp8                                                                           |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_fp64_precision                                                          |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_64bit_address                                                           |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_repeated_input_alias                                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                   | test_cudnn_batch_norm_backward                                                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                   | test_cudnn_batch_norm_backward_fp64_split                                                         |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                    | test_flash_attention_backward_native_dropout                                                      |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                    | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq                               |      0 |      0 |       1 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                                           |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_bin_edge_precision                                              |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_zero_total                                              |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                | test_histogramdd_from_bin_tensors_density_signed_weights                                          |      0 |      0 |       1 |        1 |
| tests/test_index_put_impl_.py                             | test_kunlun_nonleading_broadcast_overwrite                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_small_boundaries                                                            |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_integer_dtype_raises                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_tensorinv.py                            | test_linalg_tensorinv_complex_dtype_raises                                                        |      0 |      0 |       1 |        1 |
| tests/test_logical_not.py                                 | test_logical_not__float8                                                                          |      0 |      0 |       1 |        1 |
| tests/test_long_kthvalue.py                               | test_long_kthvalue                                                                                |      0 |      0 |       1 |        1 |
| tests/test_long_kthvalue.py                               | test_long_kthvalue_architecture_fallback                                                          |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_mm_w8a8_int8                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_mm_w8a8_int8_updates                                                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_mm_w8a8_int8_empty                                                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_mm_w8a8_int8_reject_float                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_scaled_bias                                                                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_scaled_graph_bias_updates                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_scaled_validation                                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                | test_scaled_unaligned_weight                                                                      |      0 |      0 |       1 |        1 |
| tests/test_multi_margin_loss.py                           | test_multi_margin_loss_hygon_reduced_routes                                                       |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                         | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                         | test_nan_to_num_fp64_preserves_large_finite_and_tiny_gradients                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                         | test_nan_to_num_complex_autograd_matches_native_rejection                                         |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                  | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                  | test_hw1_fixed_seed_fp64_derivative                                                               |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                  | test_hw1_nearly_constant_groups                                                                   |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cuda_complex                                                                  |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                              | test_nonzero_static_cuda_paths                                                                    |      0 |      0 |       1 |        1 |
| tests/test_pin_memory.py                                  | test_pin_memory_musa_input_ids                                                                    |      0 |      0 |       1 |        1 |
| tests/test_poisson_backward.py                            | test_nondefault_stream                                                                            |      0 |      0 |       1 |        1 |
| tests/test_random_.py                                     | test_random_float64_default_range                                                                 |      0 |      0 |       1 |        1 |
| tests/test_rms_norm.py                                    | test_rms_norm_empty_rows                                                                          |      0 |      0 |       1 |        1 |
| tests/test_rms_norm.py                                    | test_operator_contract_rms_norm_crosses_int32_element_offset                                      |      0 |      0 |       1 |        1 |
| tests/test_rot90.py                                       | test_rot90_backward_single_kernel                                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2                                                                         |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_tensor_wise                                                             |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_out_dtype_default                                                       |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_use_fast_accum                                                          |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_rejects_bias                                                            |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                        | test_scaled_grouped_mm_v2_matches_native                                                          |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_inplace_extrema_special_values                                                |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_sum_contention                                                                |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                          | test_scatter_reduce_amin_nan_layout                                                               |      0 |      0 |       1 |        1 |
| TOTAL                                                     |                                                                                                   |    617 |      2 |     120 |      739 |
|                     filepath                     |                                function                                | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | ---------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_slogdet.py                            | test_slogdet                                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_near_singular_scaled                                      |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_scaled_identity                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_singular                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_1x1                                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_empty_matrix                                              |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_empty_batch                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_multi_dim_batch                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_non_contiguous                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_nan_inf                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_invalid_inputs                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_backward                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_batched_backward                                          |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_identity                                                  |      1 |       0 |        1 |
| tests/test_soft_margin_loss.py                   | test_soft_margin_loss                                                  |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward                                             |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_matches_native_autograd                     |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_broadcast                                   |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_expanded_grad                               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_large_vector_bias                           |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_needs_input_grad                            |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_zero_scalars                                |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_dispatch                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_empty_pattern                               |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_inference_unchanged                         |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py           | test_sparse_csc_tensor_unsafe                                          |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py           | test_sparse_csc_tensor_unsafe_hybrid                                   |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py           | test_sparse_csc_tensor_unsafe_skips_index_validation                   |      1 |       0 |        1 |
| tests/test_special_entr.py                       | test_special_entr                                                      |      1 |       0 |        1 |
| tests/test_special_i0.py                         | test_special_i0                                                        |      1 |       0 |        1 |
| tests/test_special_i0.py                         | test_special_i0_out                                                    |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p                                                     |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_non_tensor                                          |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out                                                 |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_negative                                            |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_nan_inf                                             |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out_value_ranges                                    |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out_small_int                                       |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out_special_values                                  |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out_params                                          |      1 |       0 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out_broadcast                                       |      1 |       0 |        1 |
| tests/test_special_ndtr.py                       | test_special_ndtr                                                      |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward                                          |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_edge                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_scalar                                   |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py           | test_special_xlog1py_backward_needs_input_grad                         |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_all_size_one_dims                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_dim                                                       |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_dims                                                      |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_noncontiguous_layout                                      |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_result_writes_through_to_input                            |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_backward                                                  |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_out_of_range_dim_raises                                   |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_out_of_range_dims_raises                                  |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_duplicate_dims_raises                                     |      1 |       0 |        1 |
| tests/test_squeeze.py                            | test_squeeze_rejects_non_tensor                                        |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward                                                 |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_dim                                             |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_dispatch                                        |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_mean_only_nonfinite_std                         |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_complex                                         |      1 |       0 |        1 |
| tests/test_std_mean_correction.py                | test_std_mean_backward_cpu_scope                                       |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims                                                          |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_negative_dims                                            |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_scalar_and_empty                                         |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_storage_offset_preserved                                 |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_shares_storage                                           |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_autograd                                                 |      1 |       0 |        1 |
| tests/test_swapdims.py                           | test_swapdims_invalid_dims                                             |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward                                                      |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward_zero                                                 |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_torch_tan_dispatches_to_gems                                      |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_torch_tan_cpu_autograd_isolated                                   |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward_strided                                              |      1 |       0 |        1 |
| tests/test_tan_backward.py                       | test_tan_backward_first_order_only                                     |      1 |       0 |        1 |
| tests/test_threshold.py                          | test_threshold                                                         |      1 |       0 |        1 |
| tests/test_threshold.py                          | test_threshold_backward                                                |      1 |       0 |        1 |
| tests/test_trace.py                              | test_trace                                                             |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                 | test_patch_missing_nearbyint_uses_rint                                 |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors                                           |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_metadata                                  |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_strided_flat                              |      1 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_exceeds_flat                              |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_int                                                    |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_float                                                  |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_returns_three_tensors                                  |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py | test_unsafe_masked_index_put_accumulate                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input                           |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_edges                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_resize                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_errors                    |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_invalid                              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_scale_contract                       |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_deterministic                        |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_clamped_scale_cpu_reference          |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_channels_last             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_channels_last_cache_reuse            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_grad_input_channels_last_cache_reuse |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_nonfinite_cpu_reference              |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_extreme_positive_scales              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_noncontiguous                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_grad_input                      |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean                                                          |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_partial_precision                      |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_large_partial_precision_and_gradient                     |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_backward_centered_partial_coordinates                    |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_backward_short_center_zero_offset                        |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_welford_empty_partial_identity                           |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_empty_and_scalar                       |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_normalizes_dims                                          |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_host_rejects_invalid_dims                                |      1 |       0 |        1 |
| tests/test_var_mean.py                           | test_var_mean_host_rejects_unsupported_dtype                           |      1 |       0 |        1 |
| tests/test_vstack.py                             | test_accuracy_vstack                                                   |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zeros                                                             |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_inplace_boundaries_exact                                     |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_overwrites_special_values_exact                              |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_noncontiguous_storage_exact                                  |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_repeated_calls_exact                                         |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zeros_factory_poisoned_allocation_exact                           |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_launch_core_dim_limit                                        |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_real_large_input_exact                                       |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zero_capped_grid_covers_all_tiles_exact                           |      1 |       0 |        1 |
| tests/test_zeros.py                              | test_zeros_factory_capped_grid_exact                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                            | test_slogdet_complex                                                   |      0 |       1 |        1 |
| tests/test_slogdet.py                            | test_slogdet_large                                                     |      0 |       1 |        1 |
| tests/test_slogdet.py                            | test_slogdet_large_1025                                                |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py              | test_sparse_addmm_backward_single_kernel_attribution                   |      0 |       1 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py           | test_sparse_csc_tensor_unsafe_dtype                                    |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                    | test_special_airy_ai                                                   |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                    | test_special_airy_ai_small_int                                         |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                    | test_special_airy_ai_rejects_fp8                                       |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                    | test_special_airy_ai_out                                               |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                    | test_special_airy_ai_out_small_int                                     |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                    | test_special_airy_ai_out_rejects_fp8                                   |      0 |       1 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_float8                                              |      0 |       1 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_small_values                                        |      0 |       1 |        1 |
| tests/test_special_log1p.py                      | test_special_log1p_out_float8                                          |      0 |       1 |        1 |
| tests/test_squeeze.py                            | test_squeeze_keeps_conjugate_bit                                       |      0 |       1 |        1 |
| tests/test_tan_backward.py                       | test_tan_float64_precision                                             |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_fp64_opmath                          |      0 |       1 |        1 |
| tests/test_upsample_bilinear2d_backward.py       | test_upsample_bilinear2d_backward_unsupported_fp64                     |      0 |       1 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py  | test_upsample_nearest_exact3d_backward_uint8                           |      0 |       1 |        1 |
| tests/test_var_mean.py                           | test_operator_contract_var_mean_strided_fp64                           |      0 |       1 |        1 |
| tests/test_zeros.py                              | test_zero_launch_grid_capped_at_program_limit                          |      0 |       1 |        1 |
| tests/test_zeros.py                              | test_zero_capped_grid_covers_all_tiles                                 |      0 |       1 |        1 |
| TOTAL                                            |                                                                        |    127 |      22 |      149 |
