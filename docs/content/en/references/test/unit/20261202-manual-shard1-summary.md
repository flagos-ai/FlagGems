|                                filepath                                |                                           function                                            | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_dynamic_override.py                                    | test_override_call_count_snapshots_and_all_skip_restore                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_basic_override                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_multiple_overrides                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_restore_single_op                                                  |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_restore_all                                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_context_manager                                                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_list_overrides                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_override_from_file                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_override_batch_from_files                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_override_nonexistent_file                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_override_missing_function                                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_restore_without_override                                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_operator_with_kwargs                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_concurrent_registries                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestDynamicOpOverride.test_override_special_ops                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestCLIOverride.test_parse_override_spec_colon                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestCLIOverride.test_parse_override_spec_equals                                               |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestCLIOverride.test_parse_override_spec_invalid                                              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestCLIOverride.test_load_override_config_yaml                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestCLIOverride.test_load_override_config_json                                                |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestCLIOverride.test_load_override_config_missing_file                                        |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestIntegrationScenarios.test_ab_testing_scenario                                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestIntegrationScenarios.test_progressive_override                                            |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestPytestIntegration.test_override_option_registered                                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestPytestIntegration.test_override_applied_through_cli                                       |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestPytestIntegration.test_override_config_file_applied_through_cli                           |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestPytestIntegration.test_no_override_leaves_default_implementation                          |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestPytestIntegration.test_missing_operator_is_available_during_collection                    |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_pytest_parser_accepts_the_plugin                     |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_missing_candidate_aborts                             |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_missing_run_aborts                                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_unknown_unused_operator_fails_and_is_removed         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_existing_registration_uses_candidate                 |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_unused_candidate_makes_pytest_fail                   |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestRegistrarLiveOverrideResolution.test_direct_call_and_restore_work                         |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestUnimplementedOperatorOverride.test_repeated_override_restores_original_state              |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestUnimplementedOperatorOverride.test_exception_restores_existing_and_removes_added_operator |      1 |      0 |       0 |        1 |
| tests/core/test_dynamic_override.py                                    | TestUnimplementedOperatorOverride.test_file_candidate_for_missing_operator                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_computes_requested_metrics_and_preserves_duplicate_shapes                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_reads_v2_rows_and_rounds_only_serialized_metrics                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_private_rows_map_platform_key_to_public_model_column                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_v3_requires_identical_benchmark_protocols                                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_v3_protocol_is_preserved_in_comparison_output                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_rejects_ambiguous_or_incompatible_source_rows                                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_keeps_invalid_measurements_but_omits_derived_metrics                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_cli_writes_baseline_and_ours_columns                                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_rejects_cross_platform_comparison                                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_comparison_requires_platform_identity                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_non_mm_dimensions_are_preserved_in_csv_and_jsonl                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_compare_pretune.py                                 | test_rejects_different_workload_dimension_schemas                                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_inference_candidate_domain.py                      | test_run_proposer_filters_runtime_configs_outside_model_domain                                |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory                                                                              |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory_registered_on_cpu_key                                                        |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                                | test_add_relu__tensor                                                                         |      1 |      0 |       0 |        1 |
| tests/test_addr.py                                                     | test_addr                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py                       | test_validate_compressed_sparse_indices                                                       |      1 |      0 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py                       | test_validate_compressed_sparse_indices_invalid_indices                                       |      1 |      0 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py                       | test_validate_compressed_sparse_indices_large_batch                                           |      1 |      0 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py                       | test_validate_compressed_sparse_indices_invalid_metadata                                      |      1 |      0 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py                       | test_validate_compressed_sparse_indices_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy                                                                 |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_default_storage_offset                                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_resizes                                                     |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_aliases_input                                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                                       |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_float8_byte_path                                                |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                          | test_accuracy_as_strided_copy_out_float8_byte_path                                            |      1 |      0 |       0 |        1 |
| tests/test_bartlett_window.py                                          | test_bartlett_window                                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_accuracy_nested_tensor_strides                                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_stored_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_stored_transposed                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_empty_nested                                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_scalar_nesting                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_cpu_nested                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_non_nested_error                                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_dispatch_stability                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_strides.py                                    | test_nested_tensor_strides_registered_on_autograd_key                                         |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                                            | test_rowwise_prune                                                                            |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                                            | test_rowwise_prune_all_kept                                                                   |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                                            | test_rowwise_prune_none_kept                                                                  |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                                     | test_ceil                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                                     | test_ceil_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                                     | test_ceil_out                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                                | test_clamp_min                                                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                                | test_clamp_min_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                               | test_accuracy_contiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable_transposed                                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_with_nan                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_bool                                                                |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_with_nan                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_bool                                                                |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_dim0                                                                       |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_strided                                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_sparse_coo                                                                     |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_sparse_compressed                                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_matches_reference_table                                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_disjoint_from_native_neighbors                                                 |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_accuracy                                                                            |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_broadcast                                                                           |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_non_contiguous                                                                      |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p                                                                          |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64                                                                                |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty                                                                               |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty_raises                                                                        |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                                      | test_elu_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_scalar_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__int_dtypes                                                                      |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__expanded_stride_zero                                                            |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__storage_offset                                                                  |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__rejects_out_of_range_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__rejects_out_of_range_dims                                                       |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__rejects_duplicate_dims                                                          |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__rejects_inplace_on_grad_leaf                                                    |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__backward                                                                        |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__dim                                                                             |      1 |      0 |       0 |        1 |
| tests/test_squeeze_.py                                                 | test_squeeze__dims                                                                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine                                                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams                                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_half_to_even                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_accuracy_fake_quantize_per_tensor_affine_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py                          | test_fake_quantize_per_tensor_affine_invalid_qparams                                          |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal__wrap                                                             |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal__noncontiguous                                                    |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view                                   |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_accuracy_fill_diagonal__non_float                                                        |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims                                  |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                           | test_fill_diagonal__rejects_unequal_higher_dimensions                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward                                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_expanded_grad                                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_noncontiguous_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_nan_and_boundary                                                      |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_bound_rounds_to_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                                 | test_constant_pad_nd_backward                                                                 |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                                 | test_constant_pad_nd_backward_reference_grad_values                                           |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py                  | test_functional_sym_constrain_range_for_size                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_forward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_varying_lengths                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_autograd                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_weighted_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_tensor_lengths                                                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_validation_on_both_paths                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_invalid_target_layout                                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_invalid_blank                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_dispatch_overloads                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_out_reuses_registered_default                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_native_autograd_scales_by_batch                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_zero_infinity                                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_infeasible_alignment                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_empty_input                                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_empty_axis_rejected                                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_invalid_targets                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_deterministic                                                             |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_out                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_empty                                                                                |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                                      | test_gcd_noncontiguous_broadcast                                                              |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                                         | test_glu_backward_jvp                                                                         |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                                         | test_glu_backward_jvp_broadcast_dgrad                                                         |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                               | test_native_group_norm                                                                        |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                               | test_group_norm                                                                               |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                               | test_group_norm_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward_grad_input                                                           |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_same_tensors                                                     |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_tensors_same_shape                                     |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_view_of_same_storage                                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_as_strided_views                                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_dtypes                                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_shapes_different_storages                              |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_empty_tensors                                                    |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_chunk_views                                                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dtype_sweep                                                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dispatch_stability                                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors                                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weighted                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density                                                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_weighted                                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_non_uniform_bins                                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins                                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_multidim                                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_density_weighted                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_higher_dim_input                                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_outliers                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_boundary_edges                                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_weighted                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_bin_edge_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_zero_total                                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_signed_weights                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_resize                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_dtype_mismatch                                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                                  | test_arctanh                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                                  | test_arctanh_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                                  | test_arctanh_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                                  | test_irshift                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                                  | test_irshift_edge_cases                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                               | test_ior_tensor                                                                               |      1 |      0 |       0 |        1 |
| tests/test_isinf.py                                                    | test_isinf                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                               | test_gt_tensor_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                               | test_gt_tensor__byte                                                                          |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                                                  | test_igamma_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_expanded_grad                                                              |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_noncontiguous_input                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_empty                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                                     | test_linalg_ldl_factor_ex                                                                     |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_mixed_dtype_                                                                       |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_broadcast_noncontiguous_and_empty_                                                 |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_special_values_                                                                    |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_extreme_integral_exponents_                                                        |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_fp64_exponent_precision_                                                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_complex_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_complex128_exponent_precision_                                                     |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_overlapping_operands_                                                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_internally_overlapping_self_                                               |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_integer_self_                                                              |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_complex_to_real_                                                           |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_rejects_expanding_self_                                                            |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_mixed_precision_extreme_exponent_                                                  |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_int64_exponent_outside_int32_range_                                                |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_complex_integral_extremes_                                                         |      1 |      0 |       0 |        1 |
| tests/test_ldexp_.py                                                   | test_ldexp_conjugated_complex_exponent_                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_empty                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_noncontiguous                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_identity                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_degenerate_eigenvalues                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_ascending_order                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_trace_is_preserved                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_reads_requested_triangle                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_default_uplo_is_lower                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_batch_independence                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_invalid_shape                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_invalid_uplo                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_rejects_complex                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_fp64_preserved                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_autograd_input_is_detached                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_out_resize                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigvalsh.py                                          | test_linalg_eigvalsh_out_rejects_mismatched_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_lower_left                                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_upper_left                                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_right                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_unitriangular                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_batched                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_batched_multiblock                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_grid_above_core_count                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_linalg_solve_triangular_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_residual_f64                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_empty                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_large_n_f64                                                                              |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                          | test_linear_backward                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                          | test_linear_backward_grad_input_only                                                          |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                          | test_linear_backward_grad_weight_only                                                         |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                          | test_linear_backward_grad_bias_only                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                                      | test_linalg_matrix_sqrth                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                                      | test_linalg_matrix_sqrth_noncontiguous_and_lower_triangle                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                                      | test_linalg_matrix_sqrth_invalid_input                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                                      | test_linalg_matrix_sqrth_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_sqrth.py                                      | test_linalg_matrix_sqrth_out_resize                                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                              | test_logical_not                                                                              |      1 |      0 |       0 |        1 |
| tests/test_logical_not.py                                              | test_logical_not_                                                                             |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell_non_contiguous                                                        |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell_zero_sized                                                            |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell_invalid_input                                                         |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell_complex_rejected                                                      |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell_autograd_graph                                                        |      1 |      0 |       0 |        1 |
| tests/test_lstm_cell.py                                                | test_accuracy_lstm_cell_keyword_arguments                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_bias                                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_dilation                                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_groups                                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                         | test_conv_transpose3d_output_padding                                                          |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward                                                                          |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_self_only                                                                |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_other_only                                                               |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort_preserves_nan_payloads                                                             |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort_out_alias_across_sort_paths                                                        |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort_noncontiguous_empty_scalar_and_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort_rejects_complex                                                                    |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_msort.py                                                    | test_msort_out_resize_noncontiguous_alias_and_dtype_error                                     |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                                        | test_median_dim_values                                                                        |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                                        | test_median_dim_values_keepdim_shapes                                                         |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                                        | test_median_dim_values_ties                                                                   |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                                        | test_median_dim_values_strided_nonlast_reduction                                              |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                                        | test_median_dim_values_out_wrong_device                                                       |      1 |      0 |       0 |        1 |
| tests/test_median_dim_values.py                                        | test_median_dim_values_out_rejects_bad_index_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm                                                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm_no_weight                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm_aten_dispatch                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm_backward_multidim                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm_multidim_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                           | test_fused_rms_norm_backward_no_weight                                                        |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_array                                                                           |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_scalarint                                                                       |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_scalararray                                                                     |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_scalarrayint                                                                    |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_tensorarray                                                                     |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_tensorarrayint_promotion                                                        |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_output_order_and_negative_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_int_promotion                                                                   |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_quadratic_exactness                                                             |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                                 | test_gradient_error_paths                                                                     |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                                | test_multiply_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                                | test_multiply_tensor_scalar_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_various_p                                                                      |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric                                                                                |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_backward_                                                                      |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_inplace_version                                                                |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                                                | test_geometric_inplace_generator_and_identity                                                 |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                      | test_ne_                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                      | test_ne_scalar_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py                                  | test_nested_tensor_from_mask                                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py                                  | test_nested_tensor_from_mask_no_mask_check                                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask.py                                  | test_nested_tensor_from_mask_mask_check_raises                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_1d                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_lengths                                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_min_seqlen                                                  |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_nll_loss2d_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_dtypes                                                                    |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cases                                                                     |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_non_contiguous                                                            |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_argument_errors                                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_rejects_bool_arguments                                                    |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_out                                                                       |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cuda_complex                                                              |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cuda_paths                                                                |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_shares_storage                                                                   |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_low_rank_distinct_object                                                         |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_noncontiguous                                                                    |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_strided_and_expanded                                                             |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_lazy_conj_bit_forwarded                                                          |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_autograd                                                                         |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                                  | test_numpy_T_rejects_non_tensor                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor                                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor_extremes                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor_bounds                                                         |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_accuracy                                                               |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_broadcast                                                              |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_ndim3plus                                                              |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_broadcast_ndim3plus                                                    |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                        | test_pairwise_distance_fp64                                                                   |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_                                                                           |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_default_params                                                             |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_mean_std                                                                   |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_inplace_semantics                                                          |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_non_contiguous                                                             |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_empty                                                                      |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_batched_key                                                                |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_stream_continuity                                                          |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_large_offset                                                               |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                                           | test_philox_normal_statistics                                                                 |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson_varying_rates                                                                    |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson_large_lambda                                                                     |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson_zero_rate                                                                        |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                                     | test_prod                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                                     | test_prod_dim_int                                                                             |      1 |      0 |       0 |        1 |
| tests/test_prod.py                                                     | test_prod_dim_multi_tile                                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                                           | test_accuracy_quantized_lstm                                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                                           | test_accuracy_quantized_lstm_bidirectional                                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_lstm.py                                           | test_accuracy_quantized_lstm_no_bias                                                          |      1 |      0 |       0 |        1 |
| tests/test_randint_like.py                                             | test_randint_like                                                                             |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                                         | test_reflection_pad1d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                                         | test_reflection_pad1d_out                                                                     |      1 |      0 |       0 |        1 |
| tests/test_relu6.py                                                    | test_relu6                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_extremes                                                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_                                                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor__extremes                                                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy                                                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_noncontiguous_input                                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_broadcast_input                                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_storage_offset                                                     |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_independent_storage                                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_zero_dim                                                           |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_size_mismatch                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv                                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_batched                                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_large                                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_large_batched                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_out                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_rejects_complex                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_out_resizes_and_warns                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_out_rejects_unsafe_cast                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_pinv.py                                              | test_linalg_pinv_out_noncontiguous                                                            |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_decimals                                                                           |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_half_to_even                                                                       |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                                | test_rrelu_with_noise_backward                                                                |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet                                                                         |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_uniform_alpha                                                           |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_skewed_alpha                                                            |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_1d                                                                      |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_k1                                                                      |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_large_k                                                                 |      1 |      0 |       0 |        1 |
| tests/test_sample_dirichlet.py                                         | test_sample_dirichlet_tiny_alpha                                                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask                            |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor                                                                      |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_nan_inf                                                              |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_sorter                                                               |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_noncontiguous                                                        |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar                                                                      |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_tensor_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_byte_boundaries                                                             |      1 |      0 |       0 |        1 |
| tests/test_searchsorted.py                                             | test_searchsorted_scalar_byte_boundaries                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_2d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_3d                                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_broadcast                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_zero_sized                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_mixed_dtype                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_complex                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_grad                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                                            | test_linalg_matmul_double_grad                                                                |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                                      | test_sin                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_sin.py                                                      | test_sin_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv2d_forward.py                                      | test_slow_conv2d_forward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py                                | test_soft_margin_loss_backward                                                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                                        | test_sparse_bsr_tensor_explicit_size                                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                                        | test_sparse_bsr_tensor_infer_size                                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                                        | test_sparse_bsr_tensor_blocksize                                                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py                                        | test_sparse_bsr_tensor_rejects_wrong_layout                                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_tile.py                              | test_sparse_semi_structured_tile                                                              |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                           | test_special_chebyshev_polynomial_u                                                           |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                           | test_special_chebyshev_polynomial_u_tensor_n                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                           | test_special_chebyshev_polynomial_u_guard_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py                           | test_special_chebyshev_polynomial_u_guard_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_special_expit.py                                            | test_special_expit                                                                            |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                               | test_special_i1                                                                               |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                               | test_special_i1_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp                                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_multi_dim                                                              |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_single_element                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_large_values                                                           |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_negative_large_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_all_negative_inf                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_zeros                                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_logsumexp.py                                        | test_special_logsumexp_extreme_mixed                                                          |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                                            | test_special_round                                                                            |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                                            | test_special_round_out                                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                                            | test_special_round_midpoints                                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                                            | test_special_round_decimals                                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_round.py                                            | test_special_round_out_decimals                                                               |      1 |      0 |       0 |        1 |
| tests/test_special_softmax.py                                          | test_special_softmax                                                                          |      1 |      0 |       0 |        1 |
| tests/test_special_softmax.py                                          | test_special_softmax_with_dtype                                                               |      1 |      0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_config_round_trip                                                                        |      1 |      0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_benchmark_round_trip                                                                     |      1 |      0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_reload_existing_db_via_automap                                                           |      1 |      0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_blob_mode_round_trip                                                                     |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad                                                                      |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_near_mode                                                            |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_away_from_mode                                                       |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_small_output                                                         |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_mismatched_dtype_raises                                              |      1 |      0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_integer_dtype_raises                                                 |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_negative_dims                                                                   |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_scalar_and_empty                                                                |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_storage_offset_preserved                                                        |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_shares_storage                                                                  |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_autograd                                                                        |      1 |      0 |       0 |        1 |
| tests/test_swapdims.py                                                 | test_swapdims_invalid_dims                                                                    |      1 |      0 |       0 |        1 |
| tests/test_t_copy.py                                                   | test_accuracy_t_copy                                                                          |      1 |      0 |       0 |        1 |
| tests/test_t_copy.py                                                   | test_accuracy_t_copy_out                                                                      |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_optional_grads                                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_special_values                                    |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_is_differentiable                                 |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_invalid_shape                                     |      1 |      0 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py                   | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit                      |      1 |      0 |       0 |        1 |
| tests/test_tile.py                                                     | test_tile                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_act_quant.py                                                | test_act_quant_triton                                                                         |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                        | test_beam_search_score                                                                        |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                        | test_beam_search_score_                                                                       |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward                                                                      |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward_special_values                                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_no_tle_fallback                                                                          |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric_backend_distribution                                                           |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric__backend_distribution                                                          |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric_backend_layout_and_generator                                                   |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric__backend_layout_and_generator                                                  |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric_backend_invalid_p                                                              |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                                                | test_geometric__backend_invalid_p                                                             |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_paths                                                              |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_sparse_group_fallback                                              |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_bfloat16_special_values                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_padded_steps                                                              |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                                               |    506 |      1 |      15 |      522 |
|                        filepath                         |                                function                                 | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_trace.py                                     | test_trace                                                              |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward                                                    |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_autograd_chain                                     |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_middle_and_negative_dim                            |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_empty                                              |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_scalar_input                                       |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                           | test_cumsum_backward_use_gems_entry                                     |      1 |       0 |        1 |
| tests/test_histogram.py                                 | test_accuracy_histogram_bin_ct                                          |      1 |       0 |        1 |
| tests/test_histogram.py                                 | test_accuracy_histogram_bin_ct_with_range                               |      1 |       0 |        1 |
| tests/test_histogram.py                                 | test_accuracy_histogram_bin_ct_with_weight                              |      1 |       0 |        1 |
| tests/test_histogram.py                                 | test_accuracy_histogram_bin_ct_with_density                             |      1 |       0 |        1 |
| tests/test_histogram.py                                 | test_accuracy_histogram_bins_tensor                                     |      1 |       0 |        1 |
| tests/test_histogram.py                                 | test_accuracy_histogram_bins_tensor_nonuniform                          |      1 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform_                                                           |      1 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform                                                            |      1 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform_rejects_inverted_interval                                  |      1 |       0 |        1 |
| tests/test_uniform.py                                   | test_uniform_upper_bound_zero                                           |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index                                                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_with_none_and_tensor                                  |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_error_bad_index_dtype                                 |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_error_non_broadcastable_indices                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_error_empty_indices                                   |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_error_too_many_indices                                |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_non_contiguous_input                                  |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_non_contiguous_input_with_none                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                              | test_unsafe_index_zero_dim_index_negative                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                     | test_upsample_bicubic2d_aa                                              |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                     | test_upsample_bicubic2d_aa_backward                                     |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign                                                               |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out                                                           |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_                                                              |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign__noncontiguous                                                |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_special_values                                                |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_noncontiguous                                                 |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out_noncontiguous                                             |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out_resizes_empty_tensor                                      |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_out_rejects_mismatched_dtype                                  |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_empty                                                         |      1 |       0 |        1 |
| tests/test_sign.py                                      | test_sign_rejects_complex                                               |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py                  | test_accuracy__upsample_nearest_exact1d                                 |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py             | test_upsample_trilinear3d_backward                                      |      1 |       0 |        1 |
| tests/test_vector_norm.py                               | test_accuracy_vectornorm                                                |      1 |       0 |        1 |
| tests/test_weight_int4pack_mm.py                        | test_weight_int4pack_mm                                                 |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos                                                               |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos_backward                                                      |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos_backward_special_values                                       |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos_backward_empty                                                |      1 |       0 |        1 |
| tests/test_acos.py                                      | test_acos_backward_fused_kernel_count                                   |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices                                                            |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_hybrid                                                     |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_empty                                                      |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_alias_and_mutation                                         |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_uncoalesced_rejected                                       |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_unsupported_layout_raises                                  |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_dense_rejected                                             |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices                                                           |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices_uncoalesced_keeps_coordinates                             |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices_empty                                                     |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices_hybrid                                                    |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices_alias_and_mutation                                        |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices_unsupported_layout_raises                                 |      1 |       0 |        1 |
| tests/test_indices.py                                   | test__indices_dense_rejected                                            |      1 |       0 |        1 |
| tests/test_indices.py                                   | test_indices_backward_non_differentiable                                |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                           | test_linalg_cholesky                                                    |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                           | test_linalg_cholesky_upper                                              |      1 |       0 |        1 |
| tests/test_linalg_cholesky.py                           | test_linalg_cholesky_batch                                              |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__identity                                            |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__sparse_dims_grow                                    |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__hybrid_sparse_dims_grow                             |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow                                     |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow_complex                             |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__empty_reinterpret                                   |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__non_empty_rejects                                   |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__rejects_non_coo                                     |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2                                                              |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_out                                                          |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_out_integer_rejects                                          |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_range                                                        |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_integer                                                      |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_all_integer                                                  |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_special_values                                               |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_boundary_values                                              |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_noncontiguous                                                |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_zero_size                                                    |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_out_range                                                    |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_out_noncontiguous                                            |      1 |       0 |        1 |
| tests/test_atan2.py                                     | test_atan2_out_zero_size                                                |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution                                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_kernel_size                             |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_padding_stride                          |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_default_stride                          |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_bias                                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_out                                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_noncontiguous                           |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_backward                                |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_special_values                          |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_unsupported_dtype                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_input_shape                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_invalid_weight_shape                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_padding                        |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_negative_stride                         |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_non_tensor_weight                       |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py                | test_nnpack_spatial_convolution_nonsquare_kernel                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default                                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_empty                                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_uncoalesced                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype                                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim                                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_all                                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_dtype                                               |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out                                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_negative                                            |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_keeps_structural_zeros                              |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_hybrid_dense_dims                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_input                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_zero_size_dims                                          |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_integer_promotion                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_duplicate_dim_raises                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_out_of_range_dim_raises                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dense_input_raises                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_csr_input_raises                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out_dtype_mismatch_raises                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype_accumulator_precision                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_complex                                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_reaches_gems_impl                                         |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_covers_every_overload                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_matches_aten                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor                                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out                                            |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_half_way_values                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_non_contiguous                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_rejects_non_float32                            |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_empty                                          |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_dtype_mismatch                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_shape_mismatch                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_memory_format                                  |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_public_entry_keeps_layout                      |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_zero_point_range                               |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_contiguous_unchanged                           |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_matches_native_layout                      |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_preserves_offset_and_strides               |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_mismatched_qparams                         |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_rejects_per_channel_out                    |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_aliasing_input                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_uses_triton_not_native_copy                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                       | test_quantize_per_tensor_out_rejects_internally_overlapping_out         |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                  | test_sparse_bsc_tensor_unsafe                                           |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                  | test_sparse_bsc_tensor_unsafe_dtype                                     |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                  | test_sparse_bsc_tensor_unsafe_skips_index_validation                    |      1 |       0 |        1 |
| tests/test_topk.py                                      | test_topk                                                               |      1 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_3d_lastdim                                                    |      1 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_non_contiguous_input                                          |      1 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic              |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add                                                          |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_contiguous_suffix                                        |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_                                                         |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_inplace_contiguous_suffix                                |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_invalid_index                                            |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_empty_index                                              |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_repeated_indices                                         |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_short_invalid_preserves_input                            |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_multiblock_bounds                                        |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_int32_wide_bound                                         |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_inplace_rejects_expanded_destination                     |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_bf16_repeated_exact_sum                                  |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_bf16_high_precision_reference                            |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_alias_byte_ranges                                        |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_empty_validates_alpha                                    |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_layout_contract                                          |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_empty_contract                                           |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_rejects_invalid_metadata                                 |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_scalar_contract                                          |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_alias_contract                                           |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_lazy_negative_values                                     |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_lazy_negative_index                                      |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_inplace_alias_views                                      |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_revalidates_mutated_index                                |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_rejects_device_mismatch                                  |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_large_source_address                                     |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_bf16_preserves_fp32_alpha                                |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_fp16_rejects_finite_alpha_overflow                       |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty              |      1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_singleton_noncanonical_stride                            |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide                                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_                                                       |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_out                                                    |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_scalar                                          |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_scalar_                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_scalar_tensor                                          |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_dispatch                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_inplace_dispatch                                |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH                                                                 |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_non_contiguous                                                  |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_complex                                                         |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_write_through_view                                              |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_1d_raises                                                       |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_0d_warns_and_conjugates                                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_2d                                                                 |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_2d_keepdim                                                         |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_batch                                                              |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_batch_nondefault_dim                                               |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_dtype_param                                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_large                                                              |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_1d_rejected                                                        |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_same_dim_rejected                                                  |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_unsupported_ord_rejected                                           |      1 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                 | test_batch_norm_backward_elemt                                          |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_native_layer_norm                                                  |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm                                                         |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_fp32_affine                                             |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_native_layer_norm_statistics                                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_statistics_dtype_matches_aten                           |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward                                                |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_large_m                                        |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_output_mask                                    |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_from_forward                                   |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_native_layer_norm_fp32_statistics                                  |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_nvidia_paths                                            |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_fp32_affine_noncontiguous                               |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_empty_rows                                              |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize                                                          |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_right                                                    |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_int32                                                    |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_boundary_cases                                           |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_noncontiguous_input                                      |      1 |       0 |        1 |
| tests/test_outer.py                                     | test_outer                                                              |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py           | test_accuracy_fused_moving_avg_obs_fake_quant                           |      1 |       0 |        1 |
| tests/test_neg.py                                       | test_neg                                                                |      1 |       0 |        1 |
| tests/test_neg.py                                       | test_neg_                                                               |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_enable                                                             |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_enable_with_exclude                                                |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_only_enable                                                        |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_only_enable_with_yaml                                              |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_only_enable_default                                                |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin                                                               |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_                                                              |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_range                                                         |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_integer                                                       |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_boundary_values                                               |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_all_integer                                                   |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_special_values                                                |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_noncontiguous                                                 |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_zero_size                                                     |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__range                                                        |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__inplace_identity                                             |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__noncontiguous                                                |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__zero_size                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet                                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_complex                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_near_singular_scaled                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_scaled_identity                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_singular                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_1x1                                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_empty_matrix                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_empty_batch                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_multi_dim_batch                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_nan_inf                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_large                                                      |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_large_1025                                                 |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_invalid_inputs                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_backward                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_batched_backward                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_identity                                                   |      1 |       0 |        1 |
| tests/test_var.py                                       | test_accuracy_var                                                       |      1 |       0 |        1 |
| tests/test_var.py                                       | test_accuracy_var_dim                                                   |      1 |       0 |        1 |
| tests/test_var.py                                       | test_accuracy_var_correction                                            |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack                                                          |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_unpack_data_false                                        |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_unpack_pivots_false                                      |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_batched                                                  |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_out                                                      |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward                                                 |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_entry                                           |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_batched                                         |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_nondifferentiable_outputs                       |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_dispatch                                        |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py             | test__sparse_semi_structured_apply                                      |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py             | test_sparse_semi_structured_apply_dispatch                              |      1 |       0 |        1 |
| tests/test_atanh_backward.py                            | test_atanh_backward                                                     |      1 |       0 |        1 |
| tests/test_cast_Short.py                                | test_cast_Short                                                         |      1 |       0 |        1 |
| tests/test_cast_Short.py                                | test_cast_Short_strided                                                 |      1 |       0 |        1 |
| tests/test_cast_Short.py                                | test_cast_Short_complex_real_component                                  |      1 |       0 |        1 |
| tests/test_conv_depthwise3d.py                          | test_conv_depthwise3d                                                   |      1 |       0 |        1 |
| tests/test_cudnn_attention_forward.py                   | test_cudnn_attention_forward                                            |      1 |       0 |        1 |
| tests/test_glu.py                                       | test_glu                                                                |      1 |       0 |        1 |
| tests/test_glu.py                                       | test_glu_backward                                                       |      1 |       0 |        1 |
| tests/test_dswiglu.py                                   | test_dswiglu                                                            |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py | test_fake_quantize_learnable_per_tensor_affine                          |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py | test_fake_quantize_learnable_per_tensor_affine_grad_factor              |      1 |       0 |        1 |
| tests/test_clip.py                                      | test_accuracy_clip                                                      |      1 |       0 |        1 |
| tests/test_clip.py                                      | test_accuracy_clip_                                                     |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh_                                                             |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__range                                                       |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__inplace_identity                                            |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__special_values                                              |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__noncontiguous                                               |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__zero_size                                                   |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse                                                            |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_batch                                                      |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_requires_pivoting                                          |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_identity_product                                           |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_empty                                                      |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_unsupported_dtype                                          |      1 |       0 |        1 |
| tests/test_topk.py                                      | test_topk_radix_tle_large_fp32_k256_correctness                         |      0 |       1 |        1 |
| tests/test_topk.py                                      | test_topk_ascend_dsa                                                    |      0 |       1 |        1 |
| tests/test_index_add.py                                 | test_index_add_graph_replay                                             |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_dense_transpose_detection_matches_torch                            |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_edge                                                               |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_out                                                                |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_mthreads_vendor_dispatch                       |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_contract                                                 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_strides                                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_special_values                                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_real_shape                                               |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_errors                                                   |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_exact_segments                                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_core_shapes                                              |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_large_normalized_extents                                 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_saved_statistics_backward                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8                                                       |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_strides                                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_updates                                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_empty                                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_reject_float                                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_bias                                                        |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_empty_bias                                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_graph_bias_updates                                          |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_validation                                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_tensor_scales_without_bias                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_unaligned_weight                                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_prequantized                                                       |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_long_k_overflow                                                    |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mixed_scales                                                       |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_graph_updates                                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_invalid                                                            |      0 |       1 |        1 |
| TOTAL                                                   |                                                                         |    308 |      33 |      341 |
