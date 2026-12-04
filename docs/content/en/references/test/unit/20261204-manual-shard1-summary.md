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
| tests/test_assert_async.py                                             | test_assert_async                                                                             |      1 |      0 |       0 |        1 |
| tests/test_bilinear.py                                                 | test_bilinear                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar                                                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar_                                                                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d                                                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_geometry                                                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_int_vs_triple_args                                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_unbatched_input                                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_non_contiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_out_unbatched                                                        |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_empty_output                                                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_empty_batch                                                          |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_zero_in_channels                                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_invalid_arguments                                                    |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__non_contiguous                                                                |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__permuted                                                                      |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__same_dim                                                                      |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__int_and_bool                                                                  |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                                               | test_transpose__invalid_dims                                                                  |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                              | test_concatenate                                                                              |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                              | test_concatenate_empty_tensor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution                                                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_batch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_input                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_weight                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_spatial_rank                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_depthwise                                                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_transposed                                                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_is_optional                                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_groups                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_input_channel_mismatch                                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_groups_do_not_divide_channels                                                |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_weight                                                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_shape_mismatch                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rank_mismatch                                                                |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_stride                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_dilation                                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_negative_padding                                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_output_padding_too_large                                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_kernel_larger_than_padded_input                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_dilated_kernel_larger_than_input                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rejects_complex                                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_autograd_input_is_detached                                                   |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_accuracy                                                               |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_broadcast                                                              |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_eps_clamp                                                              |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_fp64                                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_backward                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_dispatch_and_compute                                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_saved_hooks_and_fresh_data                                                               |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_nondefault_stream                                                                        |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_constant_mask_scale_boundaries                                                           |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                                     | test_cumulative_trapezoid                                                                     |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                                     | test_cumulative_trapezoid_large                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                                     | test_cumulative_trapezoid_dim                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                                     | test_cumulative_trapezoid_dx                                                                  |      1 |      0 |       0 |        1 |
| tests/test_digmma.py                                                   | test_digamma_                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                                | test_dunder_or                                                                                |      1 |      0 |       0 |        1 |
| tests/test_dunder_or.py                                                | test_dunder_or_scalar                                                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                          | test_embedding_spmdm_matches_embedding_bag                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                          | test_embedding_spmdm_index_dtypes                                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                          | test_embedding_spmdm_noncontiguous_inputs                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm.py                                          | test_embedding_spmdm_validation                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2                                                                             |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask                                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even                         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_out                                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty                                |      1 |      0 |       0 |        1 |
| tests/test_fft.py                                                      | test_fft                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_forward                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_varying_lengths                                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_padded_steps                                                              |      1 |      0 |       0 |        1 |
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
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward                                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_expanded_grad                                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_noncontiguous_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_nan_and_boundary                                                      |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_bound_rounds_to_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_max_backward.py                                       | test_clamp_max_backward_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                                | test_full_like                                                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                       | test_bitwise_and_scalar                                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                                       | test_bitwise_and_scalar_                                                                      |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py                | test_binary_cross_entropy_with_logits_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py                | test_backward_real_dispatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py                | test_backward_uses_gems_compute                                                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py                | test_bce_backward_low_precision_boundaries                                                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                                          | test_grid_sampler_3d                                                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                                          | test_grid_sampler_3d_varied_output_sizes                                                      |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater_scalar                                                                           |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater_scalar_out                                                                       |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm.py                                               | test_grouped_mm                                                                               |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward_grad_input                                                           |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type                                                |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_dense_family                                   |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_sparse_family                                  |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_opaque                                         |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_cross_family                                   |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window                                                                            |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_periodic                                                                   |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_beta                                                                       |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_degenerate_lengths                                                         |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_default_device                                                             |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_only_strided_layout                                                        |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_negative_length                                                            |      1 |      0 |       0 |        1 |
| tests/test_kaiser_window.py                                            | test_kaiser_window_requires_float_dtype                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                                  | test_arctan                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_arctan_.py                                                  | test_arctan_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__acc_false                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__acc_true                                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__unsafe_param                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__error_all_none                                                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                                                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams                                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled                        |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                             | test_cat_backward                                                                             |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                             | test_backward_real_dispatch                                                                   |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                             | test_backward_uses_gems_compute                                                               |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                             | test_cat_backward_views_higher_order                                                          |      1 |      0 |       0 |        1 |
| tests/test_cat_backward.py                                             | test_cat_backward_views_one_input                                                             |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar_                                                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__byte                                                                          |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                                      | test_lcm                                                                                      |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py                     | test_native_batch_norm_legit_no_training                                                      |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py                     | test_native_batch_norm_legit_no_training_backward                                             |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py                     | test_native_batch_norm_legit_no_training_backward_noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py                     | test_native_batch_norm_legit_no_training_backward_input_only                                  |      1 |      0 |       0 |        1 |
| tests/test__native_batch_norm_legit_no_training.py                     | test_native_batch_norm_legit_no_training_backward_saved_stats_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross                                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_noncontiguous_input_and_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_rejects_different_input_ranks                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_conjugated_view                                                             |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy                                                                               |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_random                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_random_batch                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_large_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_tiny_norm                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_nan                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_batch_consistency                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_diagonal                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_zero                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_one_by_one                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_non_contiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_errors                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_out                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                                        | test_linalg_matrix_exp_out_errors                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr                                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_out                                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_out_invalid                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_non_contiguous                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_invalid_mode                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_input_not_mutated                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_zero_column                                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_rank_deficient                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_empty                                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_transposed_input                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_unsupported_dtype                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                                | test_linalg_qr_dim_lt_2                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve                                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_empty                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_noncontiguous                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_noncontiguous_multidim_lead                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_recovers_known_solution                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_dims                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_dims_defaults_to_none                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_dims_out_of_range                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_dims_duplicate                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_shape_mismatch                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_residual_is_small                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_singular_does_not_hang_or_crash                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_rejects_complex                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_fp64_preserved                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_fp64_accuracy_is_double_grade                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_tensorsolve.py                                       | test_linalg_tensorsolve_autograd_input_is_detached                                            |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_large_inplace                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_special_values                                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_noncontiguous                                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_empty                                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                                     | test_log_unsupported_dtype_raises                                                             |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2                                                                               |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_out                                                                           |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_non_finite                                                                    |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_broadcast                                                            |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_single_sided                                                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_equals_and_steps                                                     |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_non_finite                                                           |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_noncontiguous                                                        |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_registered_autograd_key                                              |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_functional                                                           |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_empty_and_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_accuracy_matches_native                                              |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                                               | test_logaddexp2_backward_rejects_complex                                                      |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                                    | test_logit                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                                    | test_logit_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                                    | test_logit_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_logit.py                                                    | test_logit_out_non_contiguous_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT                                                                                       |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_noncontiguous                                                                         |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_shares_storage                                                                        |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_autograd                                                                              |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_rank1_raises                                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_select.py                                            | test_masked_select                                                                            |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp_backward.py                                      | test_matrix_exp_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_csr                                                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_bsr                                                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_batched                                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_fresh_copy_contract                                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_row_index_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_single_row                                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_values_dtype                                                  |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_unsupported_layouts                                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_contiguous_metadata                                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_repeated_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                        | test_accuracy_crow_indices_copy_dispatch_sentinel                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter                                                                       |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_preserves_storage_geometry                                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_noncontiguous_self                                                    |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_backward                                                              |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_backward_registered_dispatch                                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_backward_selective_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_backward_noncontiguous_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_scatter.py                                       | test_as_strided_scatter_backward_single_kernel                                                |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args                                                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_invalid_indices                                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_invalid_metadata                                  |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride                              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride                      |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride                             |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_dispatch                                          |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_compressed_axis                              |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_axis_metadata                                |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices                         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py                   | test_validate_sparse_compressed_tensor_args_large_batch                                       |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss                                                                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_forward_backward_consistency                                           |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_out_variants                                                           |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_empty_batch                                                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_unbatched_none_is_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_noncontiguous_inputs                                                   |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_rejects_invalid_reduction                                              |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_rejects_invalid_p                                                      |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_validates_shapes_and_dtypes                                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_requires_vector_target_for_2d_input                                    |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_requires_vector_weight                                                 |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_out_of_bounds_target_in_subprocess                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_backward_out_of_bounds_target_in_subprocess                            |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num_                                                                              |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                                   | test_native_channel_shuffle                                                                   |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                                | test_negative_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                         | test_nested_tensor_softmax_with_shape                                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                         | test_nested_tensor_softmax_with_shape_full_length                                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros                                                                                |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_inherits_metadata                                                              |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_source_is_not_read_or_mutated                                                  |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_dtype_override                                                                 |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_explicit_device                                                                |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_sparse_layout                                                                  |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_size_argument_forms                                                            |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_bool_extent                                                                    |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_out                                                                            |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_out_resizes_buffer                                                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_out_writes_through_strided_buffer                                              |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_empty_source_still_supplies_defaults                                           |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_rejects_non_tensor_self                                                        |      1 |      0 |       0 |        1 |
| tests/test_new_zeros.py                                                | test_new_zeros_rejects_non_sequence_size                                                      |      1 |      0 |       0 |        1 |
| tests/test_nll_loss_forward.py                                         | test_nll_loss_forward                                                                         |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_backward                                                                           |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_backward_expanded_grad                                                             |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_out                                                                                |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                                | test_ones_like                                                                                |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                                | test_ones_like_empty                                                                          |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_batch                                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_broadcast                                                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_out                                                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_non_contiguous                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_out_non_contiguous                                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_dtype_mismatch                                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_pivots_dtype                                                                    |      1 |      0 |       0 |        1 |
| tests/test_patch_util.py                                               | test_vllm_extension_legacy_and_stable_abi_fallback                                            |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_rcond                                                                           |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_batch_above_cuda_grid_y_limit                                                   |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_noncontiguous                                                                   |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_empty                                                                           |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_rcond_and_rank_deficiency                                                       |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_nonfinite                                                                       |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_invalid_input                                                                   |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_autograd                                                                        |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_large_multitile_and_moore_penrose                                               |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                                                 | test_pinverse_non_diagonal_difficult_inputs                                                   |      1 |      0 |       0 |        1 |
| tests/test_polar.py                                                    | test_polar                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel                                                                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_last_axis                                                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_extremes                                                            |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_tie_cases                                                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_round_trip                                                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_float_zero_points                                                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_float_zero_points_tie_cases                                         |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_float_zero_points_qscheme_differs                                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out_matches_aten_out                                                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out_rejects_wrong_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_non_float_input                                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_float_zero_point_non_float_input                            |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_bad_axis                                                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_cpu_qparams                                                 |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_multi_dim_qparams                                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_short_qparams                                               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_integer_scales                                              |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_unsupported_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_out_of_range_zero_point                                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_zero_point_error_matches_native                                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_accepts_valid_zero_points                                           |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d                                                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_quant_params                                                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_qint_dtypes                                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_qint_dtypes                                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_default_stride                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_default_stride                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_invalid_params                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_invalid_params                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_invalid_rank                                                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_zero_sized_dims                                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_empty_batch                                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_rejects_non_quantized                                               |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_rejects_per_channel                                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_resizes                                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_adopts_input_qparams                                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_dtype_mismatch                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_preserves_storage_offset                                        |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_out_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool3d.py                                     | test_quantized_max_pool3d_non_contiguous_input                                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d                                                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_channels_last                                                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_4d_output_is_channels_last                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_matches_native_cuda                                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_3d_output_stays_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_zero_batch                                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_extreme_values                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_padding_sentinel                                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_default_stride                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_runs_triton_kernel                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_resizes                                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_preserves_offset_and_strides                                    |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_channels_last_out                                               |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_aliasing_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_mismatched_qparams                                              |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_rejects_per_channel_out                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_out_rejects_mismatched_out                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_invalid_params                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_invalid_shapes                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_max_pool2d.py                                     | test_quantized_max_pool2d_rejects_per_channel_input                                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                                | test_reflection_pad2d_backward                                                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                                | test_reflection_pad2d_backward_3d                                                             |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                                                   | test_renorm                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_renorm.py                                                   | test_renorm_                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d.py                                        | test_replication_pad3d                                                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_output.py                                            | test_resize_output                                                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval                                                                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval                                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train                                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train                                                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_sampling                                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_sampling                                                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_generator                                                               |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_generator                                                       |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval_is_side_effect_free                                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_is_side_effect_free                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_aliasing                                                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_aliasing                                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_empty                                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_non_contiguous                                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides                                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides                                                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_invalid_args                                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_invalid_args                                                    |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_byte                                                                             |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_int_rejects_inplace                                                              |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_value_ranges                                                                     |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_params                                                                           |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                                  | test_digamma_broadcast                                                                        |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                                     | test_rsub_tensor                                                                              |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                                     | test_rsub_scalar                                                                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py                | test_scaled_dot_product_attention_math_for_mps                                                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py                | test_scaled_dot_product_attention_math_for_mps_all_negative_logits                            |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py                | test_scaled_dot_product_attention_math_for_mps_weights_match_output                           |      1 |      0 |       0 |        1 |
| tests/test_igamma.py                                                   | test_igamma                                                                                   |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                           | test_select_scatter                                                                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                           | test_select_scatter_with_self_overlapping_input                                               |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                                  | test_signbit                                                                                  |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                                  | test_signbit_out                                                                              |      1 |      0 |       0 |        1 |
| tests/test_pad_circular.py                                             | test_pad_circular                                                                             |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss                                                                           |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_backward                                                                  |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_backward_scalar_grad_output                                               |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_backward_beta_zero_equal_inputs_cuda_behavior                             |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_broadcast                                                                 |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_special_values                                                            |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_out                                                                       |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_out_reduced                                                               |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_functional                                                                |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_negative_beta                                                             |      1 |      0 |       0 |        1 |
| tests/test_smooth_l1_loss.py                                           | test_smooth_l1_loss_backward_negative_beta                                                    |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_vjp                                                                                      |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_softshrink_boundaries                                                                    |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_backward_mixed_dtype_contract                                                            |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_backward_integral_promotion                                                              |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_backward_scalar_precision                                                                |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_registered_forward_backward                                                              |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_registered_backward_schema                                                               |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_out_partial_overlap                                                                      |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_pointwise_autograd                                                                       |      1 |      0 |       0 |        1 |
| tests/test_softshrink_backward.py                                      | test_native_out                                                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                                     | test_sparse_sampled_addmm                                                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                                     | test_sparse_sampled_addmm_large                                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                                     | test_sparse_sampled_addmm_out                                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_j1.py                                        | test_special_bessel_j1                                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_entr.py                                             | test_special_entr                                                                             |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform                                                                       |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform_mn                                                                    |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform_mn_scale                                                              |      1 |      0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform_mn_leading_dims                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p                                                                            |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_non_tensor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_out                                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_negative                                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_nan_inf                                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_small_values                                                               |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                               | test_special_modified_bessel_k1_small_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                               | test_special_modified_bessel_k1                                                               |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                               | test_special_modified_bessel_k1_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                               | test_special_modified_bessel_k1_out_rejects_integral_out                                      |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py                   | test_special_shifted_chebyshev_polynomial_u                                                   |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py                   | test_special_shifted_chebyshev_polynomial_u_scalar_n                                          |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_u.py                   | test_special_shifted_chebyshev_polynomial_u_                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                               | test_linalg_eig                                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                               | test_linalg_eig_batched                                                                       |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_accuracy_diag_embed                                                                      |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_diag_embed_backward                                                                      |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_diag_embed_backward_default_dims                                                         |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                               | test_diag_embed_backward_non_contiguous                                                       |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                                                | test_subtract                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                                                | test_subtract_float_alpha_rejected                                                            |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                                                | test_subtract__float_alpha_rejected                                                           |      1 |      0 |       0 |        1 |
| tests/test_subtract_.py                                                | test_subtract_                                                                                |      1 |      0 |       0 |        1 |
| tests/test_sym_size.py                                                 | test_sym_size                                                                                 |      1 |      0 |       0 |        1 |
| tests/test_tanh.py                                                     | test_tanh                                                                                     |      1 |      0 |       0 |        1 |
| tests/test_tanh.py                                                     | test_tanh_                                                                                    |      1 |      0 |       0 |        1 |
| tests/test_tanh.py                                                     | test_tanh_backward                                                                            |      1 |      0 |       0 |        1 |
| tests/test_act_quant.py                                                | test_act_quant_triton                                                                         |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                             | test_index_put_large_paged_stride_and_graph                                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                             | test_index_put_transposed_and_accumulate                                                      |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm                                                                  |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_with_alpha                                                       |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_transpose                                                        |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward                                                                      |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward_special_values                                                       |      0 |      0 |       1 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_hygon_reduced_routes                                                   |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_ascend                                                            |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_ascend                                                    |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides_ascend                                                   |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides_ascend                                           |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_stream_advances_ascend                                    |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_high_seed_ascend                                          |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend                                   |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_multi_device_ascend                                       |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py                | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare                             |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py                | test_kunlunxin_flash_negative_tail                                                            |      0 |      0 |       1 |        1 |
| tests/test_softshrink_backward.py                                      | test_backward_input_device_guard                                                              |      0 |      0 |       1 |        1 |
| tests/test_special_log1p.py                                            | test_special_log1p_float8                                                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_ctc_loss.py                                           | test_cudnn_ctc_loss_empty_target                                                              |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                                               |    546 |      1 |      21 |      568 |
|                        filepath                         |                              function                               | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype        |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward                                  |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_optional_grads                   |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_noncontiguous                    |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_end_to_end                       |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_reshaped_workspace               |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_empty                            |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_special_values                   |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py             | test_thnn_fused_lstm_cell_backward_requires_no_grad                 |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp                                                   |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_out                                               |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward                                          |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_autograd_chain                           |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_negative_and_middle_dim                  |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_wide_range                               |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_zero_length                              |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_scalar_input                             |      1 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_use_gems_entry                           |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_complex                                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy                                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_scalar                                 |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_non_contiguous                         |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_same_dim_does_not_alias                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_transpose_copy_invalid_dims                                    |      1 |       0 |        1 |
| tests/test_transpose_copy.py                            | test_accuracy_transpose_copy_float8                                 |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                        | test_patch_missing_nearbyint_uses_rint                              |      1 |       0 |        1 |
| tests/test_greater_.py                                  | test_greater_                                                       |      1 |       0 |        1 |
| tests/test_greater_.py                                  | test_greater_fp64_precision                                         |      1 |       0 |        1 |
| tests/test_unique_consecutive.py                        | test_accuracy_unique_consecutive                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                  | test_sparse_csr_tensor_unsafe                                       |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                  | test_sparse_csr_tensor_unsafe_hybrid                                |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                  | test_sparse_csr_tensor_unsafe_dtype                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                  | test_sparse_csr_tensor_unsafe_skips_index_validation                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py           | test_upsample_bilinear2d_aa_backward                                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d.py                        | test_upsample_nearest2d                                             |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py         | test_upsample_nearest_exact2d_backward                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py         | test_upsample_nearest_exact2d_backward_with_scales                  |      1 |       0 |        1 |
| tests/test_frac.py                                      | test_frac                                                           |      1 |       0 |        1 |
| tests/test_frac.py                                      | test_frac_backward                                                  |      1 |       0 |        1 |
| tests/test_frac.py                                      | test_frac_backward_dispatch_registration                            |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy                                     |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_dtype_mapping                       |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_values                              |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_noncontiguous                       |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_transposed                          |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_high_rank_noncontiguous             |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_expanded                            |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_storage_offset                      |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_1d_strided                          |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_independent_storage                 |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_conj                                |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_empty                               |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_zero_dim                            |      1 |       0 |        1 |
| tests/test_view_as_real_copy.py                         | test_accuracy_view_as_real_copy_error_paths                         |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw                          |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw_with_offset              |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw_edge_cases               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py              | test_accuracy_underscore_sobol_engine_draw_large                    |      1 |       0 |        1 |
| tests/test_xor.py                                       | test_xor                                                            |      1 |       0 |        1 |
| tests/test_xor.py                                       | test_xor_scalar                                                     |      1 |       0 |        1 |
| tests/test_negative.py                                  | test_negative                                                       |      1 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                        | test_bitwise_and_tensor                                             |      1 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                        | test_bitwise_and_tensor_                                            |      1 |       0 |        1 |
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
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_strided                               |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_noncontiguous                         |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_sparse_coo                            |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_sparse_compressed                     |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_matches_reference_table               |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_fresh_storage_and_resize_independence |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_device_is_cpu_for_cuda_input          |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_quantized_and_pinned                  |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_disjoint_from_native_neighbors        |      1 |       0 |        1 |
| tests/test_shape_as_tensor.py                           | test_accuracy_shape_as_tensor_dispatch_sentinel                     |      1 |       0 |        1 |
| tests/test_dirichlet_grad.py                            | test_dirichlet_grad                                                 |      1 |       0 |        1 |
| tests/test_range.py                                     | test_range                                                          |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum                                                 |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_dtype_and_public_api                            |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_integer_input_with_float_dtype                  |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_complex                                         |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_empty                                           |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_noncontiguous                                   |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_scalar                                          |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_special_values                                  |      1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_invalid_dim                                     |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_tensor                                                    |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar                                                    |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_tensor_inplace                                            |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar_inplace                                            |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar_byte                                               |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar_inplace_byte                                       |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar_value_ranges                                       |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar_params                                             |      1 |       0 |        1 |
| tests/test_fmod.py                                      | test_fmod_scalar_broadcast                                          |      1 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power                                                   |      1 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_negative                                          |      1 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_out                                               |      1 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh                                                           |      1 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_large_values                                              |      1 |       0 |        1 |
| tests/test_sinh.py                                      | test_sinh_                                                          |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_mixed                                             |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_tensor                                     |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_float                                             |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_float_                                            |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int                                               |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_int_                                              |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_scalar                                     |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_inplace_float                              |      1 |       0 |        1 |
| tests/test_floor_divide.py                              | test_floor_divide_scalar_inplace_int                                |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide                                                    |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_                                                   |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_out                                                |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_scalar                                      |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_scalar_                                     |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_scalar_tensor                                      |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_dispatch                                    |      1 |       0 |        1 |
| tests/test_true_divide.py                               | test_true_divide_tensor_inplace_dispatch                            |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH                                                             |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_non_contiguous                                              |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_complex                                                     |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_write_through_view                                          |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_1d_raises                                                   |      1 |       0 |        1 |
| tests/test_mH.py                                        | test_mH_0d_warns_and_conjugates                                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_2d                                                             |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_2d_keepdim                                                     |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_batch                                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_batch_nondefault_dim                                           |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_dtype_param                                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_large                                                          |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_1d_rejected                                                    |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_same_dim_rejected                                              |      1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_unsupported_ord_rejected                                       |      1 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                 | test_batch_norm_backward_elemt                                      |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_native_layer_norm                                              |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm                                                     |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_fp32_affine                                         |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_native_layer_norm_statistics                                   |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_statistics_dtype_matches_aten                       |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward                                            |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_large_m                                    |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_output_mask                                |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_from_forward                               |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_native_layer_norm_fp32_statistics                              |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_nvidia_paths                                        |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_fp32_affine_noncontiguous                           |      1 |       0 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_empty_rows                                          |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize                                                      |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_right                                                |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_int32                                                |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_boundary_cases                                       |      1 |       0 |        1 |
| tests/test_bucketize.py                                 | test_bucketize_noncontiguous_input                                  |      1 |       0 |        1 |
| tests/test_outer.py                                     | test_outer                                                          |      1 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py           | test_accuracy_fused_moving_avg_obs_fake_quant                       |      1 |       0 |        1 |
| tests/test_neg.py                                       | test_neg                                                            |      1 |       0 |        1 |
| tests/test_neg.py                                       | test_neg_                                                           |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_enable                                                         |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_enable_with_exclude                                            |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_only_enable                                                    |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_only_enable_with_yaml                                          |      1 |       0 |        1 |
| tests/test_enable_api.py                                | test_only_enable_default                                            |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin                                                           |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_                                                          |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_range                                                     |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_integer                                                   |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_boundary_values                                           |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_all_integer                                               |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_special_values                                            |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_noncontiguous                                             |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin_zero_size                                                 |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__range                                                    |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__inplace_identity                                         |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__noncontiguous                                            |      1 |       0 |        1 |
| tests/test_asin.py                                      | test_asin__zero_size                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet                                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_complex                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_near_singular_scaled                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_scaled_identity                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_singular                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_1x1                                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_empty_matrix                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_empty_batch                                            |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_multi_dim_batch                                        |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_nan_inf                                                |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_large                                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_large_1025                                             |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_invalid_inputs                                         |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_backward                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_batched_backward                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                   | test_slogdet_identity                                               |      1 |       0 |        1 |
| tests/test_var.py                                       | test_accuracy_var                                                   |      1 |       0 |        1 |
| tests/test_var.py                                       | test_accuracy_var_dim                                               |      1 |       0 |        1 |
| tests/test_var.py                                       | test_accuracy_var_correction                                        |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack                                                      |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_unpack_data_false                                    |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_unpack_pivots_false                                  |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_batched                                              |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_out                                                  |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward                                             |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_entry                                       |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_batched                                     |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_nondifferentiable_outputs                   |      1 |       0 |        1 |
| tests/test_lu_unpack.py                                 | test_lu_unpack_backward_dispatch                                    |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py             | test__sparse_semi_structured_apply                                  |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py             | test_sparse_semi_structured_apply_dispatch                          |      1 |       0 |        1 |
| tests/test_atanh_backward.py                            | test_atanh_backward                                                 |      1 |       0 |        1 |
| tests/test_cast_Short.py                                | test_cast_Short                                                     |      1 |       0 |        1 |
| tests/test_cast_Short.py                                | test_cast_Short_strided                                             |      1 |       0 |        1 |
| tests/test_cast_Short.py                                | test_cast_Short_complex_real_component                              |      1 |       0 |        1 |
| tests/test_conv_depthwise3d.py                          | test_conv_depthwise3d                                               |      1 |       0 |        1 |
| tests/test_cudnn_attention_forward.py                   | test_cudnn_attention_forward                                        |      1 |       0 |        1 |
| tests/test_glu.py                                       | test_glu                                                            |      1 |       0 |        1 |
| tests/test_glu.py                                       | test_glu_backward                                                   |      1 |       0 |        1 |
| tests/test_dswiglu.py                                   | test_dswiglu                                                        |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py | test_fake_quantize_learnable_per_tensor_affine                      |      1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine.py | test_fake_quantize_learnable_per_tensor_affine_grad_factor          |      1 |       0 |        1 |
| tests/test_clip.py                                      | test_accuracy_clip                                                  |      1 |       0 |        1 |
| tests/test_clip.py                                      | test_accuracy_clip_                                                 |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh_                                                         |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__range                                                   |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__inplace_identity                                        |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__special_values                                          |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__noncontiguous                                           |      1 |       0 |        1 |
| tests/test_atanh_.py                                    | test_atanh__zero_size                                               |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse                                                        |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_batch                                                  |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_requires_pivoting                                      |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_identity_product                                       |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_empty                                                  |      1 |       0 |        1 |
| tests/test_inverse.py                                   | test_inverse_unsupported_dtype                                      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_iluvatar_rejects_fp64              |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_edge                                                           |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_out                                                            |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_backward_mthreads_vendor_dispatch                   |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_contract                                             |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_strides                                              |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_special_values                                       |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_real_shape                                           |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_errors                                               |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_exact_segments                                       |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_core_shapes                                          |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layernorm_large_normalized_extents                             |      0 |       1 |        1 |
| tests/test_layer_norm.py                                | test_layer_norm_saved_statistics_backward                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8                                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_strides                                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_updates                                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_empty                                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mm_w8a8_int8_reject_float                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_bias                                                    |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_empty_bias                                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_graph_bias_updates                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_validation                                              |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_tensor_scales_without_bias                                     |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_scaled_unaligned_weight                                        |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_prequantized                                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_long_k_overflow                                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_mixed_scales                                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_graph_updates                                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                              | test_invalid                                                        |      0 |       1 |        1 |
| TOTAL                                                   |                                                                     |    249 |      29 |      278 |
