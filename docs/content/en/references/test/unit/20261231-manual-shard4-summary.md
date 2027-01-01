|                        filepath                         |                                             function                                              | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                     | test_override_call_count_snapshots_and_all_skip_restore                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_basic_override                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_multiple_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_restore_single_op                                                      |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_restore_all                                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_context_manager                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_list_overrides                                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_override_from_file                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_override_batch_from_files                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_override_nonexistent_file                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_override_missing_function                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_restore_without_override                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_operator_with_kwargs                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_concurrent_registries                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestDynamicOpOverride.test_override_special_ops                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestCLIOverride.test_parse_override_spec_colon                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestCLIOverride.test_parse_override_spec_equals                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestCLIOverride.test_parse_override_spec_invalid                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestCLIOverride.test_load_override_config_yaml                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestCLIOverride.test_load_override_config_json                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestCLIOverride.test_load_override_config_missing_file                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestIntegrationScenarios.test_ab_testing_scenario                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestIntegrationScenarios.test_progressive_override                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestPytestIntegration.test_override_option_registered                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestPytestIntegration.test_override_applied_through_cli                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestPytestIntegration.test_override_config_file_applied_through_cli                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestPytestIntegration.test_no_override_leaves_default_implementation                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestPytestIntegration.test_missing_operator_is_available_during_collection                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_ascend_registration_allows_privateuse1_override          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_kunlunxin_python_shim_override_only_for_cudnn_batch_norm |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_computes_requested_metrics_and_preserves_duplicate_shapes                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_reads_v2_rows_and_rounds_only_serialized_metrics                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_private_rows_map_platform_key_to_public_model_column                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_v3_requires_identical_benchmark_protocols                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_v3_protocol_is_preserved_in_comparison_output                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_rejects_ambiguous_or_incompatible_source_rows                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_keeps_invalid_measurements_but_omits_derived_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_cli_writes_baseline_and_ours_columns                                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_rejects_cross_platform_comparison                                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_comparison_requires_platform_identity                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                  | test_rejects_different_workload_dimension_schemas                                                 |      1 |      0 |       0 |        1 |
| tests/test_Concat.py                                    | test_Concat                                                                                       |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                  | test_fused_rms_norm_legal_tile_boundary_forward_backward                                          |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                  | test_fused_rms_norm_empty_forward_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test__fused_rms_norm_backward.py                  | test_fused_rms_norm_negative_view                                                                 |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_                                                                              |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_default_params                                                                |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_inplace_semantics                                                             |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_value_range                                                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_batched_key                                                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_stream_continuity                                                             |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                          | test_philox_uniform_large_offset                                                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_value_range                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_structure                                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_out                                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_rejects_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_rejects_dim                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_rejects_dense_input                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test__sparse_log_softmax_backward_data_rejects_mixed_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax_backward_data.py         | test_sparse_log_softmax_backward_data_dispatch                                                    |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py            | test__transformer_encoder_layer_fwd                                                               |      1 |      0 |       0 |        1 |
| tests/test__transformer_encoder_layer_fwd.py            | test_transformer_encoder_dense_tails                                                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_int_promote                                                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh__integer_rejects                                                                       |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_strided                                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward_registered_dispatch                                                           |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward_noncontiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward_empty                                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward_fused_kernel_count                                                            |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_backward_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_backward_registered_dispatch                                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_backward_special_values                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_backward_noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_rejects_leaf_without_writing                                                   |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_rejects_expanded_write                                                         |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_version                                                                        |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_backward_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_fused_forward_kernel_count                                                     |      1 |      0 |       0 |        1 |
| tests/test_acosh.py                                     | test_acosh_inplace_backward_fused_kernel_count                                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool2d_backward.py              | test_adaptive_max_pool2d_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                   | test_accuracy_addbmm_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_addmv_.py                                    | test_addmv_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_all                                                                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_all_dim                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_all_dims                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_all_non_contiguous_view                                                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_operator_contract_all_transposed                                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_operator_contract_all_empty_axes                                                             |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_operator_contract_all_uint8_global                                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_all_global_layout_includes_only_logical_values                                               |      1 |      0 |       0 |        1 |
| tests/test_all.py                                       | test_all_dim_keeps_nvidia_dense_provider                                                          |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py | test_amp_foreach_non_finite_check_and_unscale_                                                    |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py | test_amp_foreach_non_finite_check_and_unscale__inf                                                |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py | test_amp_foreach_non_finite_check_and_unscale__nan                                                |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py | test_amp_foreach_non_finite_check_and_unscale__mutation_contract                                  |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py | test_amp_foreach_non_finite_check_and_unscale__empty_list                                         |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange_start_dtype_inference                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange_start_float_args_follow_default_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_byte_promote                                                                          |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan__integer_rejects                                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_range                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_int_promote                                                                           |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_broadcast                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_noncontig                                                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_special_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                   | test_arctan_zero_size                                                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter                                                                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_preserves_storage_geometry                                                |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_noncontiguous_self                                                        |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_backward_registered_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_backward_selective_gradients                                              |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_backward_noncontiguous_grad                                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                        | test_as_strided_scatter_backward_single_kernel                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan.py                                      | test_atan                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_atan.py                                      | test_atan_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                | test_atleast_1d                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                | test_atleast_1d_nan_inf                                                                           |      1 |      0 |       0 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm_out                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm_backward_broadcast                                                                   |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats.py                   | test_batch_norm_gather_stats                                                                      |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py         | test_batch_norm_with_update_functional                                                            |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                      | test_binary_cross_entropy                                                                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                      | test_binary_cross_entropy_weight                                                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                      | test_binary_cross_entropy_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                      | test_binary_cross_entropy_boundary                                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                        | test_bitwise_and_tensor                                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                        | test_bitwise_and_tensor_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift_                                                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__shapes                                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__ranges                                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__counts                                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__broadcast                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                      | test_bitwise_right_shift__bools                                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_bmm_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_cached_numeric_backward_uses_new_gradients                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_matrix_backward_full_benchmark_sizes                                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_matrix_backward_saved_tensor_hooks_restore_strides                                           |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_matrix_backward_single_matrix_requires_grad                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_numeric_backward_cached_launch_uses_forward_stream                                           |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_backward_matches_cpu_fp64_with_tf32                                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm_backward.py                              | test_zero_inner_dimension_both_overloads                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_strided                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_special_values                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_integer_limits                                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_autograd                                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_complex                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_negative_view                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_cpu                                                                               |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                | test_cast_Float_sparse                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_cauchy_backward_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_cauchy_backward__leaf_error_preserves_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_cauchy_backward_strided_storage                                                              |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_backward_real_dispatch                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_backward_uses_gems_compute                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_zero_backward_results_are_independent                                                        |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_zero_backward_accumulates_into_existing_leaf_grad                                            |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_zero_backward_cached_launch_uses_forward_stream                                              |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_zero_backward_active_backend_stream                                                          |      1 |      0 |       0 |        1 |
| tests/test_cauchy_backward_.py                          | test_registered_cauchy__gradient                                                                  |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                      | test_celu                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                      | test_celu_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve                                                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_larger_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_rhs_boundaries                                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_upper                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_transpose_contiguous_factor                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_blocked_single_rhs                                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_small_gather_single_rhs                                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_fp64_blocked                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_fp32_blocked_upper                                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_fp32_blocked_lower                                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_batch                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_broadcast_batch                                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_noncontiguous_inputs                                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_scaled_inputs                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_conditioned_matrix                                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_accuracy                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_direct                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex                                                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_broadcast                                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_small_gather_conditioned                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_blocked                                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_blocked_conditioned                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_lazy_conjugate_upper                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_lazy_conjugate_with_all_gems                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_out_resizes_for_broadcast_result                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_out_noncontiguous_and_alias                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_out_safe_dtype_cast                                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_out_rejects_incompatible_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_out_rejects_different_device                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_empty_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_invalid_inputs                                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_backward_empty_rhs_zeroes_factor_grad                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_function_factor_grad_shares_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_backward_alternating_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_dispatcher_autograd                                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_forward_only_override_keeps_autograd                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_complex_backward_rejected                                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_backward_invalid_grad_shape                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_low_precision                                                                      |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_uint8_int_scalar                                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_int8_overflow_scalar                                                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_uint8_overflow_scalar                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_uint8_boundary_scalar                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_value_ranges                                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max__value_ranges                                                                      |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_params                                                                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max__params                                                                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max_broadcast                                                                          |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                 | test_clamp_max__broadcast                                                                         |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_noncontiguous_grad                                                            |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_noncontiguous_input                                                           |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_memory_format                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_dtype_mismatched_grad                                                         |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_backward_accumulates_into_grad                                                |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_empty                                                                         |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                            | test_clone_backward_is_an_identity_pass_through                                                   |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_broadcast                                                                   |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_matches_parts                                                               |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_reduces_parts                                                               |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_noncontiguous_grad                                                          |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_permuted_3d                                                                 |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_empty                                                                       |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_no_shared_storage                                                           |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_conjugated_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_rejects_invalid_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                          | test_complex_backward_rejects_real_grad                                                           |      1 |      0 |       0 |        1 |
| tests/test_conj_physical_.py                            | test_conj_physical_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                 | test_conv_depthwise2d_backward_fp32                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                 | test_conv_depthwise2d_backward_half                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                 | test_conv_depthwise2d_backward_non_contiguous                                                     |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr                                                              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_out_int32_grid                                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_scalar_input                                                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_offset_view                                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_out_offset_view                                              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_rejects_non_vector                                           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_rejects_unsupported_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_rejects_negative_size                                        |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_rejects_invalid_size                                         |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_rejects_invalid_out_int32                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py           | test_convert_indices_from_coo_to_csr_rejects_out_dtype_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                          | test_convolution_mode_2d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                          | test_convolution_mode_2d_dilation                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                          | test_convolution_mode_1d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                          | test_convolution_mode_3d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                          | test_convolution_mode_invalid_padding                                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                          | test_convolution_mode_same_strided_raises                                                         |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                 | test_copysign_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                             | test_count_nonzero                                                                                |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                             | test_count_nonzero_empty_dim                                                                      |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                             | test_count_nonzero_empty_no_dim                                                                   |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                             | test_count_nonzero_negative_dim                                                                   |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                             | test_count_nonzero_scalar                                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_identity                                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_fp64_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_out_resizes                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_out_non_contiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py               | test_cudnn_affine_grid_generator_out_rejects                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                | test_cudnn_convolution_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                | test_cudnn_convolution_backward_shape_and_dtype                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight_flatten_parameters                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight_other_dtypes                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight_errors                                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight_dispatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward                                                                              |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_autograd_chain                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_non_contiguous                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_middle_and_negative_dim                                                      |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_empty                                                                        |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_scalar_input                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_use_gems_entry                                                               |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_keeps_declared_name_when_backend_is_available                                                |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_uses_registered_privateuse1_name                                                             |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_env_override_wins                                                                            |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_falls_back_to_declared_name_without_privateuse1                                              |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_torch_fl_ascend_binds_registered_runtime                                                     |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_native_ascend_uses_npu_before_torch_fl_registration                                          |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                    | test_explicit_vendor_keeps_existing_runtime_selection                                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                          | test_diagonal_scatter                                                                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                          | test_diagonal_scatter_offset                                                                      |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                          | test_diagonal_scatter_negative_offset                                                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                          | test_diagonal_scatter_non_last_dims                                                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                          | test_diagonal_scatter_large_offset                                                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                          | test_diagonal_scatter_non_square                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                      | test_accuracy_dimV_coo                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                      | test_accuracy_dimV_matches_indices_formula                                                        |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                      | test_accuracy_dimV_unsupported_layouts_raise                                                      |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                      | test_accuracy_dimV_dispatch_stability                                                             |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                              | test_dot_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                              | test_dot_backward_functional                                                                      |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                              | test_dot_backward_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                              | test_dot_backward_use_gems_entry                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                | test_dyn_quant_pack_4bit_weight_portable_abi                                                      |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order                          |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                                              |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                | test_dyn_quant_pack_4bit_weight_zero_out_features                                                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                                          |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py              | test_embedding_bag_dense_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py              | test_embedding_bag_dense_backward_with_weights                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py              | test_embedding_bag_dense_backward_mode_sum                                                        |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                     | test_empty_permuted                                                                               |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                     | test_empty                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                     | test_empty_default_dtype                                                                          |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                              | test_erf_backward_bit_exact                                                                       |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                              | test_erf_backward_autograd                                                                        |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                              | test_erf_backward_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                              | test_erf_backward_dispatch                                                                        |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                     | test_expm1                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                     | test_expm1_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                     | test_expm1_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                     | test_expm1_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                     | test_expm1_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine_multi_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine_half_to_even                                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout                                                                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_identity                                                               |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_p_one_special_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_p_one_strided                                                          |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_empty_returns_input                                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_noncontiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_invalid_probability                                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                     | test_feature_alpha_dropout_requires_two_dimensions                                                |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_tensor                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_scalar                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_tensor_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_scalar_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_scalar_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_backward_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_backward                                                                                |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_tensor_value_gradient_mixed_dtype                                                       |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_tensor_double_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_scalar_sliced_view                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_sliced_view_tensor                                                                      |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_scalar_strided_view                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fill.py                                      | test_fill_tensor_strided_view                                                                     |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors                                                                        |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_shapes                                                                 |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_block_aligned_sizes                                                    |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_int_bool                                                               |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_zero_sized                                                             |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_element_order                                                          |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_non_contiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_mixed_dtype                                                            |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_empty_list                                                             |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_single_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_nan_inf                                                                |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                     | test_flatten_dense_tensors_rejects_non_tensor_element                                             |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_mixed                                                                           |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_tensor                                                                   |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_float                                                                           |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_float_                                                                          |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int                                                                             |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int_                                                                            |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_integer_defined_limits                                                          |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_scalar                                                                   |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_inplace_float                                                            |      1 |      0 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_inplace_int                                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_abs_inplace_fast_path                                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_abs_inplace_fallback_cases                                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_abs_inplace_int_fallback                                                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_abs_inplace_writes_through_view                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_abs_inplace_registration_is_live                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_abs_inplace_rejects_empty_list                                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_fast_path                                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_half_to_even                                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_large_magnitude                                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_fallback_cases                                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_writes_through_view                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_registration_is_live                                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_round_inplace_rejects_empty_list                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_sign_inplace_fast_path                                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_sign_inplace_fallback_cases                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_sign_inplace_int_fallback                                                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_sign_inplace_writes_through_view                                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_sign_inplace_registration_is_live                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                    | test_foreach_sign_inplace_rejects_empty_list                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_operator_markers_are_declared                                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_float                                                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_int                                                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_bool                                                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_complex                                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_rejects_unsupported_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_list_lengths                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_mixed_shapes                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_empty_and_zero_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_mixed_dtypes                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_layouts                                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_inplace                                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_inplace_writes_through_views                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_inplace_rejects_overlap                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_inplace_rejects_promotion                                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_error_parity                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_out_overload                                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_foreach_unary_registration_is_live                                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_foreach_unary_launch_count_is_independent_of_list_length                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_foreach_unary_launch_count_scales_with_dtype_groups                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_foreach_unary_launch_count_with_heterogeneous_numel                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_unary_complex_large                                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                             | test_accuracy_foreach_abs_complex_large                                                           |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                            | test_frobenius_norm                                                                               |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                            | test_frobenius_norm_zero_size                                                                     |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                            | test_frobenius_norm_duplicate_dim                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                        | test_fused_add_rms_norm                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                        | test_fused_add_rms_norm_short_rows                                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                        | test_fused_add_rms_norm_short_row_residual_access                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                        | test_gems_rms_forward_inplace_many_rows                                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__multitensor                                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__grad_scale                                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__found_inf                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__tensor_lr                                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__rejects_mixed_dtype_list                                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__rejects_grad_dtype_mismatch                                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__single_launch                                                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__heterogeneous_batch_accuracy                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__cuda_graph_capture                                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__cuda_graph_capture_amp                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__cuda_graph_capture_tensor_lr                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__tensor                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__scalar                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__backward_other                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__backward_view                                                                            |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__scalar_backward                                                                          |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__backward_rejects_leaf                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__scalar_backward_rejects_leaf                                                             |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__special_values                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__aliased_operand                                                                          |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__view_receiver                                                                            |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__invalid_operand                                                                          |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge__unsupported_dtype                                                                        |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge_empty_rejects_invalid_broadcast                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge_illegal_view_does_not_overwrite_storage                                                   |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge_backward_public_api                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge_plan_distinguishes_equal_shapes_with_different_strides                                    |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                       | test_ge_broadcast_only_other_requires_grad                                                        |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                          | test_glu_backward_jvp                                                                             |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                          | test_glu_backward_jvp_broadcast_dgrad                                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d                                                                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_oh_ne_iw                                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_nearest_half_integer                                                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_dim_one_reflection                                                           |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                       | test_grouped_mm_backward_functional                                                               |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                       | test_grouped_mm_backward_autograd                                                                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                       | test_grouped_mm_backward_matches_autograd_grad                                                    |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                       | test_grouped_mm_backward_non_contiguous                                                           |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm_backward.py                       | test_grouped_mm_backward_3d_uniform                                                               |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                            | test_hamming_window                                                                               |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                            | test_hamming_window_periodic                                                                      |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                            | test_hamming_window_periodic_alpha                                                                |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                            | test_hamming_window_periodic_alpha_beta                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                 | test_hardtanh_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                 | test_hardtanh__explicit                                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                 | test_hardtanh__special_values                                                                     |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                     | test_accuracy_histc                                                                               |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                     | test_accuracy_histc_with_range                                                                    |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                | test_huber_loss                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                | test_huber_loss_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                      | test_iand                                                                                         |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                      | test_iand_scalar_int                                                                              |      1 |      0 |       0 |        1 |
| tests/test_iand.py                                      | test_iand_scalar_bool                                                                             |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                    | test_im2col                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                    | test_im2col_channels_last_bfloat16                                                                |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                    | test_im2col_many_images                                                                           |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                    | test_im2col_many_rows                                                                             |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                    | test_im2col_row_beyond_int32                                                                      |      1 |      0 |       0 |        1 |
| tests/test_im2col.py                                    | test_im2col_each_candidate                                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__acc_false                                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__acc_true                                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__unsafe_param                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__unsafe_duplicate_accumulate                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__error_all_none                                                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__mixed_none_indices                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__empty_selection_noop                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__negative_index_wraps                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test__index_put_impl__half_accumulate_duplicates                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test_index_put_cpu_scalar_mask_cast                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                           | test_index_put_scalar_integer_row                                                                 |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_1d_dot                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_scalar                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_matvec                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_empty_contraction                                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_2d                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_dtype_mismatch                                                                         |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                     | test_inner_contraction_mismatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                | test_ior_tensor                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                      | test_accuracy_isin                                                                                |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                      | test_accuracy_isin_scalar_tensor                                                                  |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                      | test_accuracy_isin_tensor_scalar                                                                  |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py            | test_jagged_to_padded_dense_forward                                                               |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py            | test_jagged_to_padded_dense_forward_padding                                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                       | test_backward                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                       | test_dispatch_and_compute                                                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                       | test_saved_hooks_and_fresh_data                                                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                       | test_nondefault_stream                                                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                       | test_empty_normalized_dimension                                                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                       | test_strided_layer_norm_gradients                                                                 |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                      | test_leaky_relu_backward_                                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_entry_explicit_constexpr_value_is_in_do_not_specialize_key                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_entry_explicit_constexpr_dispatch_separates_constants                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_uses_process_local_lock                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_replaces_inherited_lock                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_fork_child_first_calls_share_one_lock                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_flagtune_environment_controls_operator_selection                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_tuning_mode_environment_matrix                                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_tuning_mode_defers_missing_package_handling_to_policy                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_flagtune_public_operator_selection                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_flagtune_registered_include_group                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_legacy_fallback_honors_operator_include                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_expanded_request_does_not_probe_platform_package                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_adapted_operator_rejects_invalid_cost_model_setting                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_disabled_flagtune_does_not_probe_platform_package                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_tuning_mode_rejects_non_binary_environment_values                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_adapted_libtuner_switches_default_expanded_and_cost_model                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libtuner_apply_defers_model_availability_to_policy                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_official_triton_libtuner_uses_unadapted_routes                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_decorator_cascade                                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_pass_kernel_arg_via_kw                                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_kernel_arg_apply_default                                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_threadsafety                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_descriptor_cache_key_uses_resolved_type                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_descriptor_cache_key_without_descriptor_module                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_model_bundle_missing_error_supports_older_flagtree                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_key_without_vendor_hook                                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_key_with_hygon_backend                                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_key_normalizes_descriptor_arguments                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_run_normalizes_keyword_descriptors                                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_key_orders_specialization_then_dns_then_constexpr                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_key_buckets_integers_by_triton_width                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_launch_options_key_selects_compile_options                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libentry_run_separates_compile_options                                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_hash_generation                                                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_hash_changes_when_dependency_modified                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_official_triton_treats_model_annotation_as_unadapted                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_operator_fuse_invalidates_existing_dispatch_caches                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_legacy_fallback_prunes_and_restores_tuner_state                                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_strict_prune_rejects_illegal_launches                                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_bench_treats_backend_compile_error_as_non_candidate                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_bench_still_raises_backend_compile_error_when_strict                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_strict_prune_cost_model_policy                                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_cost_model_retries_pruned_expanded_space                                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_benchmark_success_count_tracks_finite_uncached_benchmarks                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_cost_model_protocol_stays_explicit                                                           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_replay_refinement_remeasures_close_configs_without_reusing_screen                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_replay_fallback_reuses_event_config_cache_namespace                                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_config_cache_namespace_separates_replay_protocols                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_adapted_config_cache_namespace_separates_tuning_modes                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_benchmark_config_reuses_kernel_context_and_bypasses_caches                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_run_holds_tensor_arguments_weakly                                                            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_benchmark_config_rejects_released_tensor_context                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_libcache_vllm_signal_scenario                                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                  | test_tuner_releases_input_after_failure                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross_noncontiguous_input_and_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross_rejects_different_input_ranks                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                              | test_linalg_cross_conjugated_view                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                | test_linalg_householder_product                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                | test_linalg_householder_product_batched                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_gems_path_active                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_vector                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_matrix                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_batched                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_underdetermined                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_underdetermined_blocked                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_underdetermined_blocked_fp64                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_underdetermined_matrix                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_broadcast                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_tall_monolithic_edge                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_tall_blocked                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_tall_blocked_fp64                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_rank_deficient                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_near_singular                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_fp64                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_driver_rejected                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_degenerate                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_complex_fallback                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_square_wy                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_square_wy_fp64                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                              | test_linalg_lstsq_underdetermined_wy                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                  | test_linalg_lu_solve_backward                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                  | test_linalg_lu_solve_backward_lu_only                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                  | test_linalg_lu_solve_backward_b_only                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                  | test_linalg_lu_solve_backward_noncontiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                  | test_linalg_lu_solve_backward_forward_unchanged                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                  | test_linalg_lu_solve_backward_flags                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py              | test_linalg_matrix_sqrth_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py              | test_linalg_matrix_sqrth_backward_noncontiguous_lower_triangle                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py              | test_linalg_matrix_sqrth_backward_strided_grad_output                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py              | test_linalg_matrix_sqrth_backward_large_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py              | test_linalg_matrix_sqrth_backward_large_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth_backward.py              | test_linalg_matrix_sqrth_forward_keeps_inference_path                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward_partial                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward_noncontiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward_loss                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward_mode_r_raises                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward_complete_tall_raises                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr_backward.py                        | test_linalg_qr_backward_out_has_no_graph                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve                                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_empty                                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_noncontiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_noncontiguous_multidim_lead                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_recovers_known_solution                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_dims                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_dims_defaults_to_none                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_dims_out_of_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_dims_duplicate                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_shape_mismatch                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_residual_is_small                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_singular_does_not_hang_or_crash                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_rejects_complex                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_fp64_preserved                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_fp64_accuracy_is_double_grade                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                        | test_linalg_tensorsolve_autograd_input_is_detached                                                |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10                                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_out                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_special_values                                                                         |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_empty                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_noncontiguous                                                                          |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_int_promotes_to_float                                                                  |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_backward                                                                               |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_backward_expanded_grad                                                                 |      1 |      0 |       0 |        1 |
| tests/test_log10.py                                     | test_log10_backward_special_values                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                               | test_log_sigmoid                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_positive_definite                                                                     |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_batch                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_fp64_large_batch_4x4                                                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_fp64_large_batch_4x4_nonfinite                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_fp64_large_batch_4x4_stable_lu                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_fp64_large_batch_4x4_pathological                                                     |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_negative_and_singular                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_tiny_nonzero_pivots                                                                   |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_noncontiguous_and_exported_api                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_empty                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_rejects_complex                                                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_rejects_autograd                                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                    | test_logdet_errors                                                                                |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                  | test_logspace                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_batch                                                                               |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_broadcast                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_non_contiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_out_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_dtype_mismatch                                                                      |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_pivots_dtype                                                                        |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                       | test_margin_ranking_loss                                                                          |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                       | test_margin_ranking_loss_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                   | test_masked_softmax_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_negative                                                                        |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_small_k                                                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py          | test_accuracy_max_pool3d_with_indices_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_with_indices_backward.py          | test_accuracy_max_pool3d_with_indices_backward_channels_last_3d                                   |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_range_sweep                                                                       |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_noncontiguous                                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_flat_width_limit                                                                  |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_oversized_flat                                                                    |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_oversized_flat_nan                                                                |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_oversized_flat_int64_extremes                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_even_count_picks_lower_middle                                                     |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_rejects_bad_out_dtype                                                             |      1 |      0 |       0 |        1 |
| tests/test_median_out.py                                | test_median_out_rejects_cpu_out                                                                   |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm_backward.py                | test_miopen_batch_norm_backward                                                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                     |      0 |      1 |       0 |        1 |
| tests/core/test_dynamic_override.py                     | TestRegistrarLiveOverrideResolution.test_exclude_matches_dispatch_name_after_backend_rename       |      0 |      1 |       0 |        1 |
| tests/flagtune/test_pretune.py                          | test_report_conversion_requires_platform_identity                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_environment_snapshot_records_model_resolution_controls                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mul_shape_loader_aligns_optional_rhs_before_count                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mul_keeps_legacy_contract_dispatch                                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_route_platform_matches_default_manifest_catalog                                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mm_executor_resolves_route_before_tuner_lookup                                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mm_executor_keeps_non_adapted_route_out_of_model_binding                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_worker_routes_actual_tensors_once_before_binding                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_hopper_atomic_splitk_is_a_model_route                                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_operator_yaml_rejects_device_placement_policy                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_operator_yaml_rejects_arbitrary_invocation                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_shared_safe_references_cover_fields_shapes_and_invoke_args                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_shared_safe_references_reject_forward_dependencies_and_calls                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_operator_yaml_rejects_unknown_identity_namespace                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_public_operator_resolution_reports_missing_callable                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_load_new_shape_spec_with_optional_count                                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_load_legacy_shape_desc_without_count                                                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_shape_validation_is_strict                                                                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_variant_resolution_follows_public_mm_priority                                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mm_variant_filter_is_deferred_until_tensor_routing                                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_mm_parent_percentage_limit_applies_to_raw_recipes                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_percentage_shape_limit_rejects_zero_resolved_shapes                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_max_shapes_parser_accepts_counts_and_percentages                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_max_shapes_parser_rejects_invalid_limits                                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_count_sort_requires_count                                                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_random_sort_is_reproducible                                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_cli_defaults_and_sort_parser                                                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_intermediate_cleanup_is_strictly_scoped_to_run_directory                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_merge_sqlite_shards_preserves_existing_rows                                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_write_outputs_keeps_structured_jsonl_and_flat_csv                                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_worker_success_and_failure_rows_use_platform_key                                             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_generic_scheduler_prepares_cases_from_operator_yaml                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_public_batch_api_returns_input_order_and_fail_fast_state                                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes                                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_pretune.py                          | test_sqlite_url_classification                                                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py  | test_nnpack_spatial_convolution_backward_bias_only                                                |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py  | test_nnpack_spatial_convolution_weight_grad_cancellation                                          |      0 |      0 |       1 |        1 |
| tests/test__fused_rms_norm_backward.py                  | test_ascend_fused_rms_norm_wide_bounded                                                           |      0 |      0 |       1 |        1 |
| tests/test_acosh.py                                     | test_acosh__fp8                                                                                   |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_reduction_limits                                                                         |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_scalar_and_tail_accuracy                                                                 |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_grid_stride_accuracy                                                                     |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_stage_one_every_tile_accuracy                                                            |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_stage_two_multitile_accuracy                                                             |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_real_core_dim_and_ub_limits                                                              |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_noncontiguous_accuracy                                                                   |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_empty_identity_without_launch                                                            |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_floating_truth_accuracy                                                                  |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_dim_and_dims_exact_accuracy                                                              |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_dim_nested_loops_accuracy                                                                |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_all_dim_tail_masks_review                                                                    |      0 |      0 |       1 |        1 |
| tests/test_all.py                                       | test_operator_contract_all_empty_axes_no_reduce_launch                                            |      0 |      0 |       1 |        1 |
| tests/test_arange_start.py                              | test_arange_start_const_runs_bitwise                                                              |      0 |      0 |       1 |        1 |
| tests/test_arange_start.py                              | test_arange_start_index_path_bitwise                                                              |      0 |      0 |       1 |        1 |
| tests/test_arctan_.py                                   | test_arctan_range_fp8                                                                             |      0 |      0 |       1 |        1 |
| tests/test_arctan_.py                                   | test_arctan_special_values_fp8                                                                    |      0 |      0 |       1 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm_mthreads_small_m                                                                     |      0 |      0 |       1 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm_mthreads_full_bias_gemv                                                              |      0 |      0 |       1 |        1 |
| tests/test_baddbmm.py                                   | test_baddbmm_backward_broadcast_cancellation                                                      |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update_functional.py         | test_batch_norm_with_update_functional_no_running_stats                                           |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_ascend_batched_small_lower_single_rhs                                         |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_ascend_blocked_single_rhs_conditioned                                         |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                            | test_cholesky_solve_function_autograd                                                             |      0 |      0 |       1 |        1 |
| tests/test_clamp_max.py                                 | test_ascend_clamp_max_inplace_rejects_promoted_scalar                                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_rnn_flatten_weight.py                  | test_cudnn_rnn_flatten_weight_non_current_device                                                  |      0 |      0 |       1 |        1 |
| tests/test_dot_backward.py                              | test_dot_backward_large_bf16_scalar_in_place_update                                               |      0 |      0 |       1 |        1 |
| tests/test_fill.py                                      | test_evas_fill_int64_words                                                                        |      0 |      0 |       1 |        1 |
| tests/test_fill.py                                      | test_evas_fill_and_select_graph_replay                                                            |      0 |      0 |       1 |        1 |
| tests/test_fill.py                                      | test_evas_fill_word_offset_limit                                                                  |      0 |      0 |       1 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int_zero_divisor                                                                |      0 |      0 |       1 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__rejects_mixed_device_list                                                         |      0 |      0 |       1 |        1 |
| tests/test_fused_sgd_.py                                | test_fused_sgd__launches_on_param_device                                                          |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_ascend_dtypes                                                                |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_strided_grid                                                                 |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_panel_boundary                                                               |      0 |      0 |       1 |        1 |
| tests/test_grid_sampler_2d.py                           | test_grid_sampler_2d_wide_tiles                                                                   |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                 | test_hardtanh__non_contiguous_view_inplace                                                        |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                 | test_hardtanh__unsupported_dtype                                                                  |      0 |      0 |       1 |        1 |
| tests/test_im2col.py                                    | test_im2col_ascend_dynamic                                                                        |      0 |      0 |       1 |        1 |
| tests/test_im2col.py                                    | test_im2col_ascend_invalid_geometry                                                               |      0 |      0 |       1 |        1 |
| tests/test_im2col.py                                    | test_im2col_ascend_defaults                                                                       |      0 |      0 |       1 |        1 |
| tests/test_im2col.py                                    | test_im2col_ascend_payloads                                                                       |      0 |      0 |       1 |        1 |
| tests/test_im2col.py                                    | test_im2col_ascend_gradient                                                                       |      0 |      0 |       1 |        1 |
| tests/test_im2col.py                                    | test_im2col_ascend_negative_views                                                                 |      0 |      0 |       1 |        1 |
| tests/test_index_put_impl_.py                           | test_kunlun_nonleading_broadcast_overwrite                                                        |      0 |      0 |       1 |        1 |
| tests/test_index_put_impl_.py                           | test_ascend_index_put_invalid_update_preserves_destination                                        |      0 |      0 |       1 |        1 |
| tests/test_layer_norm_backward.py                       | test_gcu300_backward_operand_layout                                                               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator                              |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_enabled_flagtree_policy_propagates_contract_failures                                         |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_cost_model_failures_fuse_only_auto                                                           |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_auto_source_failure_warns_once_retries_and_recovers                                          |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure                                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_flagtree_proposer_cache_tracks_resolved_model_version                                        |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_strict_prune_auto_missing_model_retries_legacy_space                                         |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_hopper_mm_config_compiles_without_runtime_registration                                       |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_mul_config_compiles_and_binds_runtime_kernels                                                |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                  | test_libcache_concurrent_write_on_signal                                                          |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                    | test_logdet_ascend_pivot_signs                                                                    |      0 |      0 |       1 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_large_order                                                                         |      0 |      0 |       1 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_out_large_order_non_contiguous                                                      |      0 |      0 |       1 |        1 |
| tests/test_lu_solve.py                                  | test_lu_solve_panel_ragged                                                                        |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py          | test_accuracy_max_pool3d_with_indices_backward_ascend_dispatch                                    |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py          | test_accuracy_max_pool3d_with_indices_backward_ascend_autograd                                    |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_with_indices_backward.py          | test_accuracy_max_pool3d_with_indices_backward_ascend_tails                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_strides                                                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_updates                                                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_empty                                                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_reject_float                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_bias                                                                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_empty_bias                                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_graph_bias_updates                                                                    |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_validation                                                                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_tensor_scales_without_bias                                                                   |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_unaligned_weight                                                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_prequantized                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_long_k_overflow                                                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mixed_scales                                                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_graph_updates                                                                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_invalid                                                                                      |      0 |      0 |       1 |        1 |
| TOTAL                                                   |                                                                                                   |    718 |      2 |     123 |      843 |
|                      filepath                      |                                function                                 | passed | skipped | SUBTOTAL |
| -------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_mul.py                                  | test_mul_tensor_tensor                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_scalar                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_scalar_tensor                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_scalar_scalar                                                  |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_scalar_int                                              |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_scalar_int_float_scalar                                 |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_scalar_bool                                             |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_scalar_scalar_float                                            |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_tensor_                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_scalar_                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_tensor_scalar_inplace_tuning                                   |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_broadcast_shape                                                |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_complex_complex                                                |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_complex_float_tensor                                           |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_complex_int_tensor                                             |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_complex_int_scalar                                             |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2        |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_basic                                                 |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_broadcast                                             |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_noncontiguous_and_selective                           |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_mixed_dtype                                           |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_complex                                               |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_backward_fused_kernel_count                                    |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_noncontiguous_scalar_allocates_one_output                      |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_runtime_layouts_and_strided_output                             |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_inplace_strided_broadcast_once                                 |      1 |       0 |        1 |
| tests/test_multiply_.py                            | test_multiply_                                                          |      1 |       0 |        1 |
| tests/test_multiply_.py                            | test_multiply_tensor_scalar_                                            |      1 |       0 |        1 |
| tests/test_multiply_.py                            | test_multiply__spec_float                                               |      1 |       0 |        1 |
| tests/test_multiply_.py                            | test_multiply__spec_int                                                 |      1 |       0 |        1 |
| tests/test_multiply_.py                            | test_multiply__spec_broadcast                                           |      1 |       0 |        1 |
| tests/test_multiply_.py                            | test_multiply_tensor_scalar__spec                                       |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian                                                          |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_large_flat                                               |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_hygon_flat_above_block_limit                             |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim                                                      |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_large_radix_path                                         |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_all_nan_rows                                             |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_out                                                      |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim_values                                               |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim_values_large_int                                     |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim_values_non_contiguous_out                            |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_empty                                                    |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_out_empty                                                |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim_empty                                                |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_bool_unsupported                                         |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_byte_boundaries                                          |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_out_byte_boundaries                                      |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim_byte_boundaries                                      |      1 |       0 |        1 |
| tests/test_nanmedian.py                            | test_nanmedian_dim_values_byte_boundaries                               |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_backward                                                           |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_dispatch_and_compute                                               |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_compute_recording_still_rejects_native_arithmetic                  |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_saved_hooks_and_fresh_data                                         |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_nondefault_stream                                                  |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_batch_norm_small_reduction_precision                               |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_fused_batchnorm_more_seeds                                         |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_native_batch_norm_backward_single_sample                           |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_native_batch_norm_backward_preserves_eval_statistics               |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_native_batch_norm_backward_saved_statistics_follow_native_dispatch |      1 |       0 |        1 |
| tests/test_native_batch_norm_backward.py           | test_empty_spatial_native_cuda_contract                                 |      1 |       0 |        1 |
| tests/test_native_norm.py                          | test_native_norm                                                        |      1 |       0 |        1 |
| tests/test_negative_.py                            | test_negative_                                                          |      1 |       0 |        1 |
| tests/test_negative_.py                            | test_negative__low_precision                                            |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py | test_nested_tensor_from_mask_left_aligned                               |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py | test_nested_tensor_from_mask_left_aligned_edge                          |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py         | test_nested_view_from_buffer_copy                                       |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py         | test_nested_view_from_buffer_copy_oversized_tail                        |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py         | test_nested_view_from_buffer_copy_packed                                |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_                                                         |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_zero_boundary                                            |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_nan                                                      |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_inf                                                      |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_finfo_extremes                                           |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_y                                                 |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_x                                                 |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_nan_y                                             |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_inf_y                                             |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_rejects_expanding_self_                                  |      1 |       0 |        1 |
| tests/test_nll_loss_nd.py                          | test_nll_loss_nd_forward                                                |      1 |       0 |        1 |
| tests/test_nll_loss_nd.py                          | test_nll_loss_nd_backward                                               |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                      | test_norm_except_dim                                                    |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                      | test_norm_except_dim_dim                                                |      1 |       0 |        1 |
| tests/test_norm_except_dim.py                      | test_norm_except_dim_pow                                                |      1 |       0 |        1 |
| tests/test_or_tensor.py                            | test_or_tensor                                                          |      1 |       0 |        1 |
| tests/test_pad_circular.py                         | test_pad_circular                                                       |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist                                                              |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_p1                                                           |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_pinf                                                         |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_p_general                                                    |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_p0                                                           |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_p_large                                                      |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward                                                     |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_zero_distance                                       |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_p_zero                                              |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_alternating_p_and_unaligned_input                   |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_expanded_grad                                       |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_strided_grad                                        |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_no_grad_path_unchanged                              |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_grad_fn_attribution                                 |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_second_order_matches_aten                           |      1 |       0 |        1 |
| tests/test_pdist.py                                | test_pdist_backward_torch_dispatch                                      |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_backward                                                           |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_dispatch_and_compute                                               |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_saved_hooks_and_fresh_data                                         |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_nondefault_stream                                                  |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_invalid_pixel_shuffle_parameters                                   |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_pixel_shuffle_factors_and_leading_strides                          |      1 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py               | test_pixel_shuffle_input_mutation                                       |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_accuracy_poisson_nll_loss                                          |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_accuracy_poisson_nll_loss_broadcast_noncontiguous                  |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_accuracy_poisson_nll_loss_empty                                    |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_accuracy_poisson_nll_loss_boundary                                 |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_mixed_dtype_promotion                             |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_mixed_dtype_exceptions                            |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_bool_input_nonlog_rejected                        |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_complex                                           |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_complex_target_full_rejected                      |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_invalid_broadcast                                 |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_special_eps                                       |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                     | test_poisson_nll_loss_reduction_boundary                                |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_backward                                                           |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_dispatch_and_compute                                               |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_saved_hooks_and_fresh_data                                         |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_nondefault_stream                                                  |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_scalar_forward_preserves_upstream_nan_semantics                    |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_scalar_backward_native_cuda_rounding                               |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_inference_bypasses_autograd_function                               |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_backward_zero_and_negative_base                                    |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_pow_tensor_single_required_gradient_and_broadcast                  |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_pow_repeated_vjp_with_changing_grad_layout                         |      1 |       0 |        1 |
| tests/test_pow_backward.py                         | test_large_double_gradient                                              |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put_                                                               |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__negative_index                                                |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__non_contiguous                                                |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__non_contiguous_narrow_accumulate                              |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__index_source_diff_shapes                                      |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__integer                                                       |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__accumulate_duplicates                                         |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__dtypes                                                        |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__narrow_int_accumulate_wraparound                              |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__bool_accumulate_is_logical_or                                 |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__high_rank                                                     |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__empty_self_raises                                             |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__empty_index_is_noop                                           |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__index_out_of_range                                            |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__index_boundary_valid                                          |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__device_mismatch_raises                                        |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__index_dtype_and_numel_raise                                   |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__expanded_self_raises                                          |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__aliased_index_or_source_raises                                |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__interleaved_views_allowed                                     |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__disjoint_views_same_storage                                   |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__strided_source                                                |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__strided_index                                                 |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__transposed_index_and_source                                   |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__view_of_larger_storage                                        |      1 |       0 |        1 |
| tests/test_put_.py                                 | test_put__complex32_rejected                                            |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                       | test_accuracy_quantized_lstm                                            |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                       | test_accuracy_quantized_lstm_bidirectional                              |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                       | test_accuracy_quantized_lstm_no_bias                                    |      1 |       0 |        1 |
| tests/test_randint_like.py                         | test_randint_like                                                       |      1 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py            | test_reflection_pad3d_backward                                          |      1 |       0 |        1 |
| tests/test_renorm_.py                              | test_renorm_                                                            |      1 |       0 |        1 |
| tests/test_replication_pad3d_backward.py           | test_replication_pad3d_backward                                         |      1 |       0 |        1 |
| tests/test_replication_pad3d_backward.py           | test_replication_pad3d_backward_rejects_mismatched_leading_shape        |      1 |       0 |        1 |
| tests/test_resize_output.py                        | test_resize_output                                                      |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_forward_modes                                             |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_comprehensive_forward_shapes                              |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_large_hidden                                              |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_dropout_one                                               |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_data                                                      |      1 |       0 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_data_dispatch                                             |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                        | test_rowwise_prune                                                      |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                        | test_rowwise_prune_all_kept                                             |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                        | test_rowwise_prune_none_kept                                            |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_tensor                                                        |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_scalar                                                        |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_tensor                                               |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_scalar                                               |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_mixed_dtype_broadcast                                |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_tensor_complex_alpha                                          |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_scalar_complex_alpha                                          |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_rejects_complex_alpha_for_real_tensors                        |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_rejects_boolean_alpha_for_complex_tensors                     |      1 |       0 |        1 |
| tests/test_rsub.py                                 | test_rsub_backward_complex_alpha                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math                                  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_gqa                              |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_broadcast_heads                  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_legacy_positional_scale          |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_empty_heads                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast    |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_empty_grid                       |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_scaled_dot_product_attention_math_invalid_gqa                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py    | test_flaggems_sdpa_math_dispatch_gqa                                    |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_import_enumerates_all_cases_without_device_calls                   |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_ascend_known_fnuz_conversion_is_unsupported                        |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_unrelated_compiler_errors_are_not_skipped                          |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_metax_known_native_rowwise_rejection                               |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_other_native_errors_are_not_skipped                                |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_resource_and_unknown_errors_propagate                              |      1 |       0 |        1 |
| tests/test_scaled_mm.py                            | test_unselected_tests_do_not_probe                                      |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor                                                |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_nan_inf                                        |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_sorter                                         |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_scalar                                                |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_out                                            |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_scalar_out                                            |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_byte_boundaries                                       |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_scalar_byte_boundaries                                |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_strided                                   |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_noncontiguous                             |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_sparse_coo                                |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_sparse_compressed                         |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_matches_reference_table                   |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_fresh_storage_and_resize_independence     |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_device_is_cpu_for_cuda_input              |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_quantized_and_pinned                      |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_disjoint_from_native_neighbors            |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                      | test_accuracy_shape_as_tensor_dispatch_sentinel                         |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin                                                                |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_                                                               |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_torch_compile                                                  |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_torch_compile_training                                         |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_torch_compile_inference_mode                                   |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_torch_compile_dispatches_gems_kernel                           |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_abstract_never_launches                                        |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_fake_backward_never_launches                                   |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_meta_matches_kernel                                            |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_graph_ops_match_eager_gradients                                |      1 |       0 |        1 |
| tests/test_sin.py                                  | test_sin_real_tensors_keep_triton                                       |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_basic                                                   |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_default_args                                            |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_negative_start_end                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_step                                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_edge_cases                                              |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_negative_dim                                            |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_int_dtype                                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_all_dtypes                                              |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_float8_bitwise                                          |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_complex                                                 |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_lazy_conj_neg                                           |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_non_contiguous_input                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_invalid_args                                            |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out                                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_vs_aten_all_dtypes                                  |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_mismatched_size                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_dtype_mismatch                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_device_mismatch                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_overlapping                                         |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_internal_overlap                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_non_contiguous_input                                |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_int64_index                                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d                                                |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_geometry                                       |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_int_vs_triple_args                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_unbatched_input                                |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_out                                            |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_out_unbatched                                  |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_empty_output                                   |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_empty_batch                                    |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_zero_in_channels                               |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_invalid_arguments                              |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                  | test_slow_conv_dilated3d_deep_fp32_contraction                          |      1 |       0 |        1 |
| tests/test_sobol_engine_ff_.py                     | test_sobol_engine_ff_                                                   |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_vjp                                                                |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_softshrink_boundaries                                              |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_backward_mixed_dtype_contract                                      |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_backward_integral_promotion                                        |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_backward_scalar_precision                                          |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_registered_forward_backward                                        |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_registered_backward_schema                                         |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_out_partial_overlap                                                |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_pointwise_autograd                                                 |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                  | test_native_out                                                         |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py             | test_sparse_bsc_tensor_unsafe                                           |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py             | test_sparse_bsc_tensor_unsafe_dtype                                     |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py             | test_sparse_bsc_tensor_unsafe_skips_index_validation                    |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py          | test_sparse_coo_tensor_with_dims                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py          | test_sparse_coo_tensor_with_dims_dtypes                                 |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py          | test_sparse_coo_tensor_with_dims_default_dtype                          |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py          | test_sparse_coo_tensor_with_dims_out                                    |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py          | test_sparse_coo_tensor_with_dims_rejects_bad_layout                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims.py          | test_sparse_coo_tensor_with_dims_rejects_size_mismatch                  |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_value_ranges                                           |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_sparse_self                                            |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_out                                                    |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_nan_inf                                                |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_backward                                               |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_shape_mismatch                                         |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_rejects_dense_mask                                     |      1 |       0 |        1 |
| tests/test_sparse_mask.py                          | test_sparse_mask_dispatch                                               |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py        | test_sparse_sampled_addmm_backward                                      |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py        | test_sparse_sampled_addmm_backward_non_contiguous                       |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py        | test_sparse_sampled_addmm_backward_needs_input_grad                     |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py        | test_sparse_sampled_addmm_backward_batched_csr_non_contiguous           |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm_backward.py        | test_sampled_addmm_structural_mask_dispatch                             |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py                    | test_backend_overrides_existing_export                                  |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py                    | test_backend_adds_declared_name                                         |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py                    | test_backend_internal_function_is_not_exported                          |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py                    | test_declared_exports_ignores_wildcard                                  |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py       | test_special_chebyshev_polynomial_u                                     |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py       | test_special_chebyshev_polynomial_u_small_int                           |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py       | test_special_chebyshev_polynomial_u_tensor_n                            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py       | test_special_chebyshev_polynomial_u_guard_scalar                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py       | test_special_chebyshev_polynomial_u_guard_tensor                        |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py               | test_special_erfcx_backward                                             |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py               | test_special_erfcx_backward_strides                                     |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py               | test_special_erfcx_backward_edges                                       |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py               | test_special_erfcx_backward_negative_views                              |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py               | test_special_erfcx_double_backward                                      |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py               | test_special_erfcx_forward_only_override                                |      1 |       0 |        1 |
| tests/test_special_i0.py                           | test_special_i0                                                         |      1 |       0 |        1 |
| tests/test_special_i0.py                           | test_special_i0_out                                                     |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py        | test_special_legendre_polynomial_p                                      |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py        | test_special_legendre_polynomial_p_various_n                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py           | test_special_modified_bessel_i1                                         |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py           | test_special_modified_bessel_i1_out                                     |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0                                  |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_out                              |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_strided                          |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_fp32_positive_values             |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_special_values                   |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_edge_values                      |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_empty                            |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_rejects_unsupported_dtype        |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_rejects_non_float_out_buffer     |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_rejects_positional_out           |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k0.py    | test_special_scaled_modified_bessel_k0_rejects_non_tensor_input         |      1 |       0 |        1 |
| tests/test_special_spherical_bessel_j0.py          | test_special_spherical_bessel_j0                                        |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                | test_split_with_sizes_copy                                              |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                | test_split_with_sizes_copy_different_dims                               |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                | test_split_with_sizes_copy_edge_cases                                   |      1 |       0 |        1 |
| tests/test_sspaddmm.py                             | test_sspaddmm                                                           |      1 |       0 |        1 |
| tests/test_sspaddmm.py                             | test_sspaddmm_out                                                       |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean                                                           |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_dim                                                       |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_correction                                                |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_names_dim                                                 |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_correction_names                                          |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_correction_out                                            |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_empty_reduction                                           |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_empty_negative_correction_does_not_warn                   |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_empty_output_warning                                      |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_warns_for_nonpositive_dof                                 |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_complex_nonpositive_dof_is_componentwise                  |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_dim_errors                                                |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_numerical_stability                                       |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_numerical_stability_with_first_outlier                    |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_large_global_reduction                                    |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_low_precision_accumulates_in_float32                      |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_rows_core_and_tail                                        |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_row_dtypes                                                |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_rows_stability                                            |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_rows_nonfinite                                            |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_backward_scalar_virtual_axis                              |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_backward_real_degenerate_dof                              |      1 |       0 |        1 |
| tests/test_std_mean.py                             | test_std_mean_backward_empty_dim_nonfinite_delta                        |      1 |       0 |        1 |
| tests/test_sum_to_size.py                          | test_sum_to_size                                                        |      1 |       0 |        1 |
| tests/test_sum_to_size.py                          | test_sum_to_size_extreme                                                |      1 |       0 |        1 |
| tests/test_t_copy.py                               | test_accuracy_t_copy                                                    |      1 |       0 |        1 |
| tests/test_t_copy.py                               | test_accuracy_t_copy_out                                                |      1 |       0 |        1 |
| tests/test_t_copy.py                               | test_accuracy_t_copy_edge_shapes                                        |      1 |       0 |        1 |
| tests/test_t_copy.py                               | test_accuracy_t_copy_rejects_3d_and_above                               |      1 |       0 |        1 |
| tests/test_t_copy.py                               | test_accuracy_t_copy_out_edge_shapes                                    |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                       | test_typed_pointer                                                      |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                       | test_typed_pointer_reinterpret_with_offset                              |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                       | test_typed_pointer_as_is                                                |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                       | test_strided_buffer_slice                                               |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype            |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward                                      |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_optional_grads                       |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_noncontiguous                        |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_end_to_end                           |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_flat_workspace                       |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_reshaped_workspace                   |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_large_bias_shape                     |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_empty                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_special_values                       |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_requires_no_grad                     |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_flat_launcher_stream_and_device      |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                   | test_to_sparse_backward_sparse_grad                                     |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                   | test_to_sparse_backward_dense_grad                                      |      1 |       0 |        1 |
| tests/test_transform_bias_rescale_qkv.py           | test__transform_bias_rescale_qkv                                        |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril                                                               |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_noncontiguous                                                 |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_wide_exact_row_dispatch                                       |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_tiny_batched_tile_dispatch                                    |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_tiny_batched_tile_correctness                                 |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out                                                           |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out_resizes                                                   |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out_aliases_input                                             |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out_noncontiguous_out                                         |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out_sliced_leading_batch_out                                  |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out_extreme_diagonal_noncontiguous_out                        |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_out_strided_dispatch_guards                                   |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace                                                       |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_strided_batched_view                                  |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_expanded_view                                         |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_overlapping_as_strided_view                           |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_empty                                                         |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_empty                                                 |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_extreme_diagonal                                      |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_invalid_rank                                                  |      1 |       0 |        1 |
| tests/test_tril.py                                 | test_tril_inplace_invalid_rank                                          |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc                                                              |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_                                                             |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_special_values                                               |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_always_rounds_towards_zero                                   |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_integer_input                                                |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_small_int_input                                              |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_empty                                                        |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_value_ranges                                                 |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc__value_ranges                                                |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_value_ranges_byte                                            |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_params                                                       |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_dtype_extremes                                               |      1 |       0 |        1 |
| tests/test_trunc.py                                | test_trunc_broadcast                                                    |      1 |       0 |        1 |
| tests/test_uniform.py                              | test_uniform_                                                           |      1 |       0 |        1 |
| tests/test_uniform.py                              | test_uniform                                                            |      1 |       0 |        1 |
| tests/test_uniform.py                              | test_uniform_rejects_inverted_interval                                  |      1 |       0 |        1 |
| tests/test_uniform.py                              | test_uniform_upper_bound_zero                                           |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index                                                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_with_none_and_tensor                                  |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_error_bad_index_dtype                                 |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_error_non_broadcastable_indices                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_error_empty_indices                                   |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_error_too_many_indices                                |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_non_contiguous_input                                  |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_non_contiguous_input_with_none                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                         | test_unsafe_index_zero_dim_index_negative                               |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_view_stride_inference_matches_native                               |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_vjp                                                                |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_registered_forward_backward                                        |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_rank9_and_scalar_view                                              |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_index_autograd                                                     |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_unsafe_view_inplace_alias_and_gradient                             |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_logical_view_flags                                                 |      1 |       0 |        1 |
| tests/test_unsafe_view_backward.py                 | test_noncontiguous_negative_gradient                                    |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa                                              |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_uint8_and_layout                             |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_transposed_input                             |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_out                                          |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_vec                                          |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_vec_requires_one_size                        |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py          | test_upsample_nearest3d_backward                                        |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py          | test_upsample_nearest3d_backward_with_scales                            |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py          | test_upsample_nearest3d_backward_grad_input                             |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py        | test_upsample_trilinear3d_backward                                      |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py   | test_value_selecting_reduction_backward                                 |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py   | test_value_selecting_reduction_backward_max_dim                         |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py   | test_value_selecting_reduction_backward_min_dim                         |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward                                                  |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_long_row                                         |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_fp64_denominator                                 |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_tile_boundary                                    |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_grad_paths                                       |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_empty                                            |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_closed_form                                      |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_default_correction_is_none                       |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_noncontiguous_layouts                            |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_broadcast_gradients                              |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_e2e_partial_and_backward_shortcuts               |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_forward_only_override                            |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_degenerate_correction                            |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_reaches_triton_autograd                          |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_keeps_cpu_autograd                               |      1 |       0 |        1 |
| tests/test_var_mean_backward.py                    | test_var_mean_backward_scalar_and_empty_dim_contract                    |      1 |       0 |        1 |
| tests/test_vstack.py                               | test_accuracy_vstack                                                    |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self                                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_scalar                                                  |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_scalar_other                                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_out                                                     |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_out_cross_device                                        |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_strided_storage                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_boundaries                                 |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_scalar                                     |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_invalid_broadcast_raises_runtime_error                       |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_end_to_end                                           |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_direct                                               |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_expanded_grad                                        |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_empty                                                |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_forward_only_override                                |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_rejected_call_preserves_data                         |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_version_increments_exactly_once                      |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_grid_capped_at_program_limit                         |      1 |       0 |        1 |
| tests/test_zero_backward.py                        | test_zero_backward_keeps_cpu_autograd                                   |      1 |       0 |        1 |
| tests/test_mul.py                                  | test_mul_fp8                                                            |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_mthreads_fp8_overflow                                          |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_fp8_                                                           |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_contiguous_alias_expanded                                      |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_large_tensor_scalar                                            |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_large_tensor_scalar_dtypes                                     |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_large_tensor_scalar_inplace                                    |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_complex_grid_meta_review                                       |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_complex_grid_stride_review                                     |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_metax_fp8_broadcast_signed_zero                                |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_metax_fp8_scalar_signed_zero                                   |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_metax_e5m2_overflow_rounding                                   |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_outer_broadcast_survives_int_only_next_power_of_2              |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_evas_mul_wide_integer                                              |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_small_numel_wide_storage_span                                  |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_mul_wide_nd_stride_after_narrow_layout                             |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_hopper_head_mul                                                    |      0 |       1 |        1 |
| tests/test_mul.py                                  | test_train_heads                                                        |      0 |       1 |        1 |
| tests/test_multiply_.py                            | test_multiply__low_precision_fp8                                        |      0 |       1 |        1 |
| tests/test_multiply_.py                            | test_klx_multiply_conjugate_destination                                 |      0 |       1 |        1 |
| tests/test_negative_.py                            | test_negative__fp8                                                      |      0 |       1 |        1 |
| tests/test_nested_view_from_buffer_copy.py         | test_nested_view_from_buffer_copy_packed_backward                       |      0 |       1 |        1 |
| tests/test_nested_view_from_buffer_copy.py         | test_nested_view_from_buffer_copy_packed_complex                        |      0 |       1 |        1 |
| tests/test_nested_view_from_buffer_copy.py         | test_nested_view_from_buffer_copy_non_partition_mutation                |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_shapes                                                 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_dtypes                                                 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_dst_types                                              |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_scale_alg                                              |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_block_sizes                                            |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_batched_input                                          |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_correctness_boundary_blocks                                        |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_scale_shape                                                        |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_should_use_triton_returns_bool                                     |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_pick_rows_valid                                                    |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_plan_reuse                                                         |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_plan_repr                                                          |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_plan_shape_mismatch_raises                                         |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_invalid_dst_type_raises                                            |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_invalid_scale_alg_raises                                           |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_invalid_block_size_raises                                          |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_invalid_round_mode_raises                                          |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_invalid_axis_raises                                                |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_1d_input_raises                                                    |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_non_contiguous_input                                               |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_output_dtype_fp8_e4m3                                              |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_output_dtype_fp8_e5m2                                              |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_output_shape                                                       |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                 | test_output_device                                                      |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_gate_engages                                         |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_gate_defers                                          |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_gate_limits_follow_element_width                     |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax                                                      |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_out                                                  |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_half_to_float                                        |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_neg_inf                                              |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_at_row_cap                                           |      0 |       1 |        1 |
| tests/test_rdna4_softmax.py                        | test_rdna4_softmax_non_contiguous                                       |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_projection_k_chunks                                       |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_projection_edges                                          |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_chunked_multilayer                                        |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_noncontiguous_input                                       |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_noncontiguous_bias                                        |      0 |       1 |        1 |
| tests/test_rnn_tanh.py                             | test_rnn_tanh_kunlunxin_dropout_kernel                                  |      0 |       1 |        1 |
| tests/test_rsub.py                                 | test_evas_rsub_wide_integer                                             |      0 |       1 |        1 |
| tests/test_scaled_mm.py                            | test_scaled_mm                                                          |      0 |       1 |        1 |
| tests/test_scaled_mm.py                            | test_scaled_mm_out                                                      |      0 |       1 |        1 |
| tests/test_scaled_mm.py                            | test_scaled_mm_empty                                                    |      0 |       1 |        1 |
| tests/test_scaled_mm.py                            | test_scaled_mm_schema                                                   |      0 |       1 |        1 |
| tests/test_scaled_mm.py                            | test_scaled_mm_fast_route                                               |      0 |       1 |        1 |
| tests/test_scaled_mm.py                            | test_scaled_mm_descriptor_dtype_switch                                  |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_staged_2d                                   |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_staged_lengths                              |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_staged_1d                                   |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_staged_out                                  |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_staged_noncontiguous_out                    |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_staged_fallback                             |      0 |       1 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_kunlunxin_mixed_dtype                                 |      0 |       1 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_neg_view                                            |      0 |       1 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_conj_view                                           |      0 |       1 |        1 |
| tests/test_softshrink_backward.py                  | test_backward_input_device_guard                                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py       | test_special_chebyshev_polynomial_u_rejects_fp8                         |      0 |       1 |        1 |
| tests/test_std_mean.py                             | test_kunlun_std_mean_registered_backward                                |      0 |       1 |        1 |
| tests/test_std_mean.py                             | test_kunlun_std_mean_backward_group_layout_fp64                         |      0 |       1 |        1 |
| tests/test_t_copy.py                               | test_accuracy_t_copy_edge_shapes_fp8                                    |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_inplace_ascend                                               |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_inplace_integer_ascend                                       |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_inplace_rejects_before_write                                 |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_inplace_gradient_ascend                                      |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_separate_storage_ascend                                      |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_float8_byte_path                                             |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_value_ranges_fp8                                             |      0 |       1 |        1 |
| tests/test_trunc.py                                | test_trunc_ascend_fp8_encodings                                         |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_large_upsample_axis                          |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_declines_oversized_tiles                     |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                | test_upsample_lanczos2d_aa_dispatch                                     |      0 |       1 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_overlapping_output_rejected                |      0 |       1 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_graph_reloads_inputs                       |      0 |       1 |        1 |
| TOTAL                                              |                                                                         |    502 |      97 |      599 |
