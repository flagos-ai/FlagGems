|                       filepath                        |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_external_baseline_runtime.py          | test_measurement_preserves_native_execution_and_skip_contract               |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_named_binding_handles_default_parameters                               |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_no_baseline_does_not_describe_inputs_or_query_device                   |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_real_tensor_descriptors_keep_layout_nested_roles_and_mixed_dtypes      |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_pytest_option_loads_baseline_and_can_reset_to_disabled                 |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_scheduler_passes_absolute_baseline_path_as_one_shell_argument          |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_scheduler_imports_shared_report_parser                                 |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_factory_benchmark_passes_target_device_to_external_matching            |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_device_objects_are_described_without_allocating_on_an_accelerator      |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_argsort_subclass_accepts_dtype_in_both_runners                         |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_blas_serial_and_worker_run_apply_external_baseline                     |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_blas_subprocess_forwards_baseline_and_preserves_worker_result          |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_blas_external_miss_retains_native_result                               |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_named_metadata_missing_default_parameter_keeps_native_ratio            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                         | test_status_uses_stderr_and_flush                                           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                         | test_exception_chain_redacts_url_secrets                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                         | test_status_closed_stream_does_not_fail                                     |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                | test__saturate_weight_to_fp16                                               |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                | test__saturate_weight_to_fp16_extreme_values                                |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                | test__saturate_weight_to_fp16_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                | test__saturate_weight_to_fp16_nan                                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                     | test_accuracy_adaptive_avg_pool2d_forward                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                     | test_accuracy_adaptive_avg_pool2d_boundary_layout                           |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                     | test_accuracy_adaptive_avg_pool2d_out                                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                     | test_accuracy_adaptive_avg_pool2d_out_layout                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                     | test_accuracy_adaptive_avg_pool2d_out_resizes                               |      1 |      0 |       0 |        1 |
| tests/test_addbmm_.py                                 | test_accuracy_addbmm_                                                       |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py                   | test_affine_grid_generator                                                  |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                  | test_arange                                                                 |      1 |      0 |       0 |        1 |
| tests/test_assert_async.py                            | test_assert_async                                                           |      1 |      0 |       0 |        1 |
| tests/test_bilinear.py                                | test_bilinear                                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                       | test_bitwise_or_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                       | test_bitwise_or_scalar_                                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d                                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_geometry                                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_int_vs_triple_args                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_unbatched_input                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_out                                                |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_out_unbatched                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_empty_output                                       |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_empty_batch                                        |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_zero_in_channels                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                     | test_slow_conv_dilated3d_invalid_arguments                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py             | test_sign_special_values                                                    |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                  | test_col2im                                                                 |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                       | test_conv_tbc_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                               | test_copysign_                                                              |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                   | test_cross                                                                  |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                   | test_cross_default_dim                                                      |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                   | test_cross_noncontiguous_input_and_out                                      |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                   | test_cross_rejects_different_input_ranks                                    |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod                                                                |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_dtype                                                          |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_low_precision_multitile                                        |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace                                                        |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace_long_row_int16                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace_low_precision_multitile                                |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace_non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace_non_contiguous_tile_boundary                           |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace_dtype_mismatch                                         |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_inplace_bool_unsupported                                       |      1 |      0 |       0 |        1 |
| tests/test_cumprod.py                                 | test_cumprod_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                            | test_column_stack                                                           |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                            | test_column_stack_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                            | test_exception_column_stack                                                 |      1 |      0 |       0 |        1 |
| tests/test_dropout.py                                 | test_dropout                                                                |      1 |      0 |       0 |        1 |
| tests/test_dropout.py                                 | test_native_dropout_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                    | test_embedding_spmdm_grad_matches_reference                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                    | test_embedding_spmdm_grad_noncontiguous_inputs                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                    | test_embedding_spmdm_grad_validation                                        |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist.py                          | test_euclidean_dist                                                         |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                     | test_eye                                                                    |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                     | test_eye_m                                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout_identity                                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout_p_one_special_values                             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout_empty_returns_input                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout_invalid_probability                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                   | test_feature_alpha_dropout_requires_two_dimensions                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                    | test_fmax                                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                    | test_fmax_with_nan                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                    | test_fmax_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                      | test_clamp_min_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                      | test_clamp_min_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                      | test_clamp_min_backward_noncontiguous_input                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                      | test_clamp_min_backward_nan_and_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                      | test_clamp_min_backward_rounded_bound                                       |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py | test_functional_sym_constrain_range_for_size                                |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_vjp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_registered_forward_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_rank9_and_scalar_view                                                  |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_index_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_prepared_fresh_gradients                                               |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_prepared_current_stream_and_hooks                                      |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_prepared_saved_tensor_hook_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_sort_backward_saves_indices_and_allows_input_mutation                  |      1 |      0 |       0 |        1 |
| tests/test_sort_backward.py                           | test_sort_backward_preserves_index_version_check                            |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                     | test_gcd                                                                    |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                     | test_gcd_out                                                                |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                     | test_gcd_special_values                                                     |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                     | test_gcd_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_gcd.py                                     | test_gcd_noncontiguous_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                        | test_glu_backward_jvp                                                       |      1 |      0 |       0 |        1 |
| tests/test_glu_backward_jvp.py                        | test_glu_backward_jvp_broadcast_dgrad                                       |      1 |      0 |       0 |        1 |
| tests/test_grouped_mm.py                              | test_grouped_mm                                                             |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                             | test_hardsigmoid_                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                             | test_hardsigmoid__non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                             | test_hardsigmoid__special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                             | test_hardsigmoid                                                            |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                             | test_hardsigmoid_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_same_tensors                                   |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_different_tensors_same_shape                   |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_view_of_same_storage                           |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_as_strided_views                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_different_dtypes                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_different_shapes_different_storages            |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_empty_tensors                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_chunk_views                                    |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_dtype_sweep                                    |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                  | test__has_same_storage_numel_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors                                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_weighted                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_density                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_density_weighted                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_non_uniform_bins                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_many_bins                                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_many_bins_multidim                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_many_bins_density_weighted                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_higher_dim_input                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_outliers                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_boundary_edges                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_dims                                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_out                                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_out_weighted                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_bin_edge_precision                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_density_zero_total                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_density_signed_weights                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_out_resize                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_out_dtype_mismatch                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py            | test_histogramdd_from_bin_tensors_out_non_contiguous                        |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                 | test_arctanh                                                                |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                 | test_arctanh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctanh.py                                 | test_arctanh_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                 | test_irshift                                                                |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                 | test_irshift_edge_cases                                                     |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                            | test_gt_inplace_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                            | test_gt_inplace_version_invalidates_saved_tensor                            |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                            | test_gt_inplace_rejects_grad_leaf                                           |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                            | test_gt_inplace_tensor_other_only_grad_broadcast                            |      1 |      0 |       0 |        1 |
| tests/test_gt_backward_.py                            | test_gt_inplace_version_of_non_grad_receiver                                |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                | test_isfinite                                                               |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py          | test_jagged_to_padded_dense_forward                                         |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py          | test_jagged_to_padded_dense_forward_padding                                 |      1 |      0 |       0 |        1 |
| tests/test_lcm_.py                                    | test_lcm_                                                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_default_form                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_dtype_conversion                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_dtype_conversion_float64                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_int_overload_keeps_input_dtype                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_hybrid                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_out                                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_backward                                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_backward_hybrid                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_backward_all_single                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_special_values_dtype_conversion                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_rejects_dtype_in_default_form                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_rejects_half_to_float                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_rejects_out_of_range_dim                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_rejects_zero_dim_input                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_rejects_dense_input                                    |      1 |      0 |       0 |        1 |
| tests/test__sparse_softmax.py                         | test_sparse_softmax_dispatch                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_random                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_random_batch                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_positive_definite                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_negative_determinant                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_diagonal                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_singular                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_errors                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                              | test_linalg_det_out_errors                                                  |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_non_dual                                         |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_level_ignored_for_non_dual                       |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_offset_and_expanded                              |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_transposed                                       |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_dual_level0                                      |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_invalid_level_for_dual                           |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_dual_level_is_scoped                             |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_dual_strided                                     |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_requires_grad                                    |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_no_grad_mode                                     |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_inference_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_mutation_through_view                            |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_mutation_through_tangent                         |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_dispatch_stability                               |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_return_structure                                 |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_vf_binding                                       |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_dual_dtype_behavior                              |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_empty_and_size_one                               |      1 |      0 |       0 |        1 |
| tests/test__unpack_dual.py                            | test_accuracy__unpack_dual_registry_wiring                                  |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                     | test_mixed_dtypes_linear                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_slogdet.py                          | test_linalg_slogdet                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                           | test_linalg_vander                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                           | test_linalg_vander_with_N                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                           | test_linalg_vander_complex                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                           | test_linalg_vander_with_N_complex                                           |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                              | test_log_normal                                                             |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                              | test_log_normal_params                                                      |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                              | test_log_normal_moments                                                     |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                              | test_log_normal_moments_large_std                                           |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                              | test_log_normal_large_shapes                                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as                                                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_view_strided                                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_materialized_copy                                           |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_special                                                     |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_other_has_no_gradient                                       |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_complex_copy                                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_dispatch                                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_tile_kernel                                                 |      1 |      0 |       0 |        1 |
| tests/test_reshape_as.py                              | test_reshape_as_tile_plan_rejects_inexpressible                             |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                          | test_logit_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                          | test_logit_backward_eps                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py        | test_make_per_tensor_quantized_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py        | test_make_per_tensor_quantized_tensor_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py        | test_make_per_tensor_quantized_tensor_empty                                 |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py        | test_make_per_tensor_quantized_tensor_out                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_reference                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_alpha_types                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_bias_shape                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_special_values                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_invalid_ndim                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py              | test_cudnn_convolution_add_relu_out                                         |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_                                                           |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_fast                                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_backward_                                                  |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_inplace_version                                            |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_lower_tail                                                 |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_no_repeated_blocks                                         |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_far_left_tail                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_consecutive_calls_advance_generator                        |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                            | test_exponential_race_matches_categorical                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_layout                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_empty_batch                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_empty_channel                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_invalid                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_deterministic                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_out                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_large_reduction                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_fp64_precision                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_64bit_address                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_out_strided                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_out_input_alias                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_invalid_tensors                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_spatial_boundaries                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_repeated_input_alias                              |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_channel_tiles                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_large_dilation                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                    | test_convolution_backward_fresh_buffers                                     |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm.py                       | test_miopen_batch_norm                                                      |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm.py                       | test_miopen_batch_norm_eval                                                 |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                   | test_moe_load_balance_loss_matches_reference                                |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                   | test_tle_path_with_irregular_large_shape                                    |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                   | test_noncontiguous_logits_and_mask                                          |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                   | test_all_masked_tokens_return_zero                                          |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                   | test_default_top_k_is_two                                                   |      1 |      0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                   | test_moe_load_balance_loss_validation                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward                                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_empty_batch                             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_nan_and_inf                             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_large_class_watchdog_path               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_large_class_full_target                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_large_class_duplicate                   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_large_class_duplicate_tail              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_large_class_empty_prefix                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_large_class_bucket_boundaries           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_many_rows_target_length_reduce          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_invalid_target_values_raise             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises   |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_invalid_target_metadata_raises          |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_invalid_input_shape_raises              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_backward                                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_backward_dtypes                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py          | test_multilabel_margin_loss_forward_backward_single_kernel                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_positive_definite                                               |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_batch                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_fp64_large_batch_4x4                                            |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_fp64_large_batch_4x4_nonfinite                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_fp64_large_batch_4x4_stable_lu                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_fp64_large_batch_4x4_pathological                               |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_negative_and_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_tiny_nonzero_pivots                                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_noncontiguous_and_exported_api                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_rejects_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_rejects_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                  | test_logdet_errors                                                          |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention                                            |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention_self_attention                             |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention_no_weights                                 |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention_no_average                                 |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention_src_mask                                   |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention_key_padding_mask                           |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py             | test_native_multi_head_attention_generic_mask                               |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_3d                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_2d                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_sum_s                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_cache_invalidation                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_ragged_idx                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_backward_3d                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_backward_zero_length                         |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_backward_ragged_idx                          |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py               | test_nested_from_padded_tensor_backward_needs_input_grad                    |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                 | test_nested_to_padded_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                 | test_nested_to_padded_tensor_padding                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                 | test_nested_to_padded_tensor_dispatch                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_to_padded_tensor.py                 | test_nested_to_padded_tensor_output_size                                    |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter                                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_                                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_out_none                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_inplace_is_self                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_rejects_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_edge_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_nan                                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_infinity                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                               | test_nextafter_small_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                 | test_nonzero                                                                |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                               | test_accuracy_not_equal                                                     |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                               | test_accuracy_not_equal_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_or_tensor.py                               | test_or_tensor                                                              |      1 |      0 |       0 |        1 |
| tests/test_pad_packed_sequence.py                     | test_pad_packed_sequence                                                    |      1 |      0 |       0 |        1 |
| tests/test_pad_packed_sequence.py                     | test_pad_packed_sequence_padding                                            |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                           | test_pdist_forward                                                          |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                           | test_pdist_forward_p1                                                       |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                           | test_pdist_forward_pinf                                                     |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                           | test_pdist_forward_general_p                                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_with_non_tensor_input                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_mismatch_input_num1                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_mismatch_input_num2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_mismatch_input_num3                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_mismatch_output_num                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_missing_input_info                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_no_tensor_inputs1                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_no_tensor_inputs2                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_no_outputs1                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_no_outputs2                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_illegal_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_function_schema_multiple_outputs                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_without_non_tensor_args                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_non_tensor_args                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_multiple_outputs                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_broadcasting                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_broadcasting2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_predefined_out                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_some_predefined_out1                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_some_predefined_out2                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_bool_input_and_output                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_manual_instantiation                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_nd_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_different_stride_order                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_gsl                                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_0d_task                                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_zero_sized_task_unary                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_zero_sized_task_binary                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_multithread                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_with_multiprocess                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_elementwise_tensor_tensor                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_elementwise_tensor_scalar                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_elementwise_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_elementwise_mixed_real_complex                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_cross_tensor_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_cross_tensor_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_cross_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                       | test_complex_real_inputs_bypass                                             |      1 |      0 |       0 |        1 |
| tests/test_prelu.py                                   | test_prelu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm                                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_channels_last                                     |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_zero_output_scale                                 |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_bad_size                                          |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_bad_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out                                               |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out_mismatched_qparams                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out_resizes                                       |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out_storage_offset                                |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out_wrong_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                    | test_quantized_batch_norm_out_wrong_device                                  |      1 |      0 |       0 |        1 |
| tests/test_rand.py                                    | test_rand                                                                   |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel                                                                  |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_contiguous_view_path                                             |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_copy_path                                                        |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_copy_path_ranks                                                  |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_complex                                                          |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_lazy_conj_bit_kept_on_view_path                                  |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_neg_materialized_value                                           |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_rejects_non_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                   | test_ravel_rejects_sparse_layout                                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py               | test_reflection_pad3d_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                  | test_repeat                                                                 |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                      | test_accuracy_reshape_alias_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                      | test_accuracy_reshape_alias_copy_noncontiguous_input                        |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                      | test_accuracy_reshape_alias_copy_storage_offset                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                      | test_accuracy_reshape_alias_copy_independent_storage                        |      1 |      0 |       0 |        1 |
| tests/test_reshape_alias_copy.py                      | test_accuracy_reshape_alias_copy_zero_dim                                   |      1 |      0 |       0 |        1 |
| tests/test_resolve_neg.py                             | test_accuracy_resolve_neg                                                   |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                    | test_roll_single_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                    | test_roll_multi_dims                                                        |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                    | test_roll_flatten                                                           |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                    | test_roll_with_non_dense_input                                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                  | test_rrelu_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                  | test_rrelu__custom_bounds                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                  | test_rrelu__inplace                                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                  | test_rrelu__training                                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                  | test_rrelu__non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                        | test_rwkv_mmsparsity                                                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py  | test_scaled_dot_product_efficient_attention                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py  | test_scaled_dot_product_efficient_attention_causal                          |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py  | test_scaled_dot_product_efficient_attention_logsumexp                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_sparse_sparse_matmul                                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_sparse_sparse_matmul_structure_and_zeros                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_sparse_sparse_matmul_out                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_sparse_sparse_matmul_rejects_shape_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_sparse_sparse_matmul_rejects_dtype_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_sparse_sparse_matmul_rejects_dense_operand                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_sparse_matmul.py                    | test_dispatch_reaches_gems_impl                                             |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                    | test_set_source_tensor                                                      |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                    | test_set_source_tensor_storage_offset                                       |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                    | test_set_default                                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack                                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_int_bool                                                        |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_zero_sized                                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_element_order                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_nan_inf                                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_mixed_dtype_promotion                                           |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_mixed_real_complex                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_rejects_mismatched_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_rejects_empty_list                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_rejects_non_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                  | test_dstack_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_infer_size                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_conversion_and_strides                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_scalar_values                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_invalid_inputs                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_coalesced                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_registration_scope                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_mismatched_devices                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_autograd                                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_pin_memory                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_pin_memory_rejection                                 |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_large_reduction                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_size_overflow                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_cpu_transfer                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_invariant_check                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_explicit_size                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_explicit_validation                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_explicit_pin_memory                                  |      1 |      0 |       0 |        1 |
| tests/test_sobol_engine_initialize_state_.py          | test_sobol_engine_initialize_state_                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                       | test_sparse_csc_tensor_explicit_size                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                       | test_sparse_csc_tensor_infer_size                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                       | test_sparse_csc_tensor_infer_size_trailing_empty_rows                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                       | test_sparse_csc_tensor_aliases_values                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                       | test_sparse_csc_tensor_rejects_dtype_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                       | test_sparse_csc_tensor_roundtrip_to_csr                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_with_bias                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_n_ne_k                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_activation                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_with_bias_shapes                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_non_contiguous_weight                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_out_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_sparse_semi_structured_linear.py           | test_sparse_semi_structured_linear_strided_weight                           |      1 |      0 |       0 |        1 |
| tests/test_special_bessel_y1.py                       | test_special_bessel_y1                                                      |      1 |      0 |       0 |        1 |
| tests/test_special_erfcx.py                           | test_special_erfcx                                                          |      1 |      0 |       0 |        1 |
| tests/test_special_i0.py                              | test_special_i0                                                             |      1 |      0 |       0 |        1 |
| tests/test_special_i0.py                              | test_special_i0_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_log_softmax.py                     | test_special_log_softmax                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_log_softmax.py                     | test_special_log_softmax_large_n                                            |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                           | test_special_ndtri                                                          |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                           | test_special_ndtri_edge_values                                              |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                           | test_special_ndtri_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_special_ndtri.py                           | test_special_ndtri_unsupported_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py  | test_special_shifted_chebyshev_polynomial_w                                 |      1 |      0 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py  | test_special_shifted_chebyshev_polynomial_w_n_out_of_range                  |      1 |      0 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                   | test_split_with_sizes_copy                                                  |      1 |      0 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                   | test_split_with_sizes_copy_different_dims                                   |      1 |      0 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                   | test_split_with_sizes_copy_edge_cases                                       |      1 |      0 |       0 |        1 |
| tests/test_sum_to_size.py                             | test_sum_to_size                                                            |      1 |      0 |       0 |        1 |
| tests/test_sum_to_size.py                             | test_sum_to_size_extreme                                                    |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                     | test_lt_                                                                    |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                     | test_lt_scalar_                                                             |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                          | test_typed_pointer                                                          |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                          | test_typed_pointer_reinterpret_with_offset                                  |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                          | test_typed_pointer_as_is                                                    |      1 |      0 |       0 |        1 |
| tests/test_tensor_wrapper.py                          | test_strided_buffer_slice                                                   |      1 |      0 |       0 |        1 |
| tests/test_threshold.py                               | test_threshold                                                              |      1 |      0 |       0 |        1 |
| tests/test_threshold.py                               | test_threshold_backward                                                     |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py          | test_blas_paired_inputs_match_native_abi_before_timing                      |      0 |      1 |       0 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_training_cli_requires_config_and_variant                               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_training_cli_rejects_unsafe_variant                                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_training_cli_rejects_negative_progress_interval                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_status_and_disabled_progress_have_explicit_output_contract             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_training_rejects_same_platform_with_different_architectures            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_training_exports_platform_identity_and_retained_architecture           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_routed_training_separates_model_dtype_groups                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_routed_training_excludes_unsupported_rows                              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_routed_training_does_not_export_empty_or_failed_collection             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_collection_rows_are_flattened_to_streaming_training_jsonl              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_mul_collection_rows_reuse_derived_variant_inputs                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_collection_failure_uses_workload_not_model_input_dimensions            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_collection_failure_reports_missing_workload_dimensions                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_generic_config_timing_serialization_uses_triton_quantile_order         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_generic_config_progress_interval_handles_environment_values            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_worker_log_forwarding_buffers_partial_lines                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                 | test_worker_environment_contains_device_and_database_overrides              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                         | test_model_loaded_once_per_version                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                         | test_proposer_cache_separates_outer_package_versions                        |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py            | test_index_put_large_paged_stride_and_graph                                 |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py            | test_index_put_transposed_and_accumulate                                    |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                          | test_accuracy_cslt_sparse_mm                                                |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                          | test_accuracy_cslt_sparse_mm_with_alpha                                     |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                          | test_accuracy_cslt_sparse_mm_transpose                                      |      0 |      0 |       1 |        1 |
| tests/test__sparse_softmax.py                         | test__sparse_softmax_rejects_fp8_in_default_form                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                       | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                   | test_ravel_strided_offset_lazy_bits                                         |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                   | test_ravel_bfloat16_lazy_neg_copy                                           |      0 |      0 |       1 |        1 |
| tests/test_sparse_coo_tensor.py                       | test_sparse_coo_tensor_device_index                                         |      0 |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py       | test_stage_deepseek_v4_mega_moe_inputs_accuracy                             |      0 |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py       | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size              |      0 |      0 |       1 |        1 |
| TOTAL                                                 |                                                                             |    520 |      1 |      31 |      552 |
|                      filepath                      |                             function                              | passed | skipped | SUBTOTAL |
| -------------------------------------------------- | ----------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_cast_Half.py                            | test_cast_Half                                                    |      1 |       0 |        1 |
| tests/test_cast_Half.py                            | test_cast_Half_strided                                            |      1 |       0 |        1 |
| tests/test_cast_Half.py                            | test_cast_Half_special_values                                     |      1 |       0 |        1 |
| tests/test_cast_Half.py                            | test_cast_Half_complex_layout                                     |      1 |       0 |        1 |
| tests/test_cast_Half.py                            | test_cast_Half_complex_noncontiguous_grad                         |      1 |       0 |        1 |
| tests/test_cast_Half.py                            | test_cast_Half_autograd                                           |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz                                                        |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_edge_cases                                             |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_large_reduction                                        |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_empty_input                                            |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_single_length_dim                                      |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_invalid_dim                                            |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_int_promotion                                          |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_fp64                                                   |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_complex                                                |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_bool                                                   |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_invalid_dx                                             |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_empty_dim_ordering                                     |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_single_length_dim_ordering                             |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_bool_complex_ordering                                  |      1 |       0 |        1 |
| tests/test_trapz.py                                | test_trapz_backward                                               |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign                                                     |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_out                                                 |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_byte                                                |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_value_ranges                                        |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_out_value_ranges                                    |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign__value_ranges                                       |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_params                                              |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_out_params                                          |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign__params                                             |      1 |       0 |        1 |
| tests/test_copysign.py                             | test_copysign_broadcast                                           |      1 |       0 |        1 |
| tests/test_unfold_backward.py                      | test_unfold_backward                                              |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py               | test_unique_dim_consecutive_int                                   |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py               | test_unique_dim_consecutive_float                                 |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py               | test_unique_dim_consecutive_edge                                  |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py               | test_unique_dim_consecutive_wide_rows                             |      1 |       0 |        1 |
| tests/test_rnn_relu.py                             | test_rnn_relu                                                     |      1 |       0 |        1 |
| tests/test_rnn_relu.py                             | test_rnn_relu_direct_wrapper                                      |      1 |       0 |        1 |
| tests/test_rnn_relu.py                             | test_rnn_relu_direct_backward                                     |      1 |       0 |        1 |
| tests/test_rnn_relu.py                             | test_rnn_relu_large_hidden                                        |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax                                          |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_int_conversion                           |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_int_default_dtype                        |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_special_values                           |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_int_special_values                       |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_backward                                 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_empty_input                              |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_uncoalesced_input                        |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_out                                      |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_rejects_invalid_dim                      |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_rejects_scalar_input                     |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_rejects_unsupported_dtype                |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_rejects_invalid_dtype_param              |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_rejects_half_to_float                    |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test__sparse_log_softmax_rejects_dense_input                      |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                  | test_sparse_log_softmax_dispatch                                  |      1 |       0 |        1 |
| tests/test_upsample_nearest3d.py                   | test_upsample_nearest3d                                           |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py    | test_upsample_nearest_exact3d_backward                            |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py    | test_upsample_nearest_exact3d_backward_uint8                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py    | test_upsample_nearest_exact3d_backward_noncontiguous              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py    | test_upsample_nearest_exact3d_backward_grad_input                 |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_basic                                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_default_args                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_negative_start_end                                |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_step                                              |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_edge_cases                                        |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_negative_dim                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_int_dtype                                         |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_all_dtypes                                        |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_float8_bitwise                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_complex                                           |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_lazy_conj_neg                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_non_contiguous_input                              |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_invalid_args                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out                                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_vs_aten_all_dtypes                            |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_mismatched_size                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_non_contiguous                                |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_dtype_mismatch                                |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_device_mismatch                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_overlapping                                   |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_internal_overlap                              |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_non_contiguous_input                          |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_int64_index                                       |      1 |       0 |        1 |
| tests/test_vstack.py                               | test_accuracy_vstack                                              |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self                                                   |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_scalar                                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_scalar_other                                      |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_out                                               |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_self_out_cross_device                                  |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_strided_storage                      |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_boundaries                           |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_scalar                               |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_invalid_broadcast_raises_runtime_error                 |      1 |       0 |        1 |
| tests/test_zeros_like.py                           | test_zeros_like                                                   |      1 |       0 |        1 |
| tests/test_i0.py                                   | test_i0                                                           |      1 |       0 |        1 |
| tests/test_i0.py                                   | test_i0_                                                          |      1 |       0 |        1 |
| tests/test_i0.py                                   | test_i0_out                                                       |      1 |       0 |        1 |
| tests/test_i0.py                                   | test_i0_backward                                                  |      1 |       0 |        1 |
| tests/test_normal.py                               | test_normal_                                                      |      1 |       0 |        1 |
| tests/test_normal.py                               | test_normal_float_float_                                          |      1 |       0 |        1 |
| tests/test_normal.py                               | test_normal_float_tensor                                          |      1 |       0 |        1 |
| tests/test_normal.py                               | test_normal_tensor_float                                          |      1 |       0 |        1 |
| tests/test_normal.py                               | test_normal_honors_generator                                      |      1 |       0 |        1 |
| tests/test_normal.py                               | test_normal_tensor_tensor                                         |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                       | test_scaled_softmax_forward                                       |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                       | test_scaled_softmax_backward                                      |      1 |       0 |        1 |
| tests/test_compute_linear_combination.py           | test_compute_linear_combination                                   |      1 |       0 |        1 |
| tests/test_compute_linear_combination.py           | test_compute_linear_combination_higher_rank                       |      1 |       0 |        1 |
| tests/test_compute_linear_combination.py           | test_compute_linear_combination_extreme                           |      1 |       0 |        1 |
| tests/test_compute_linear_combination.py           | test_compute_linear_combination_out                               |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py            | test_cudnn_batch_norm_backward_fp64_split                         |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_                                                   |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_zero_boundary                                      |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_nan                                                |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_inf                                                |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_finfo_extremes                                     |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_y                                           |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_x                                           |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_nan_y                                       |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_scalar_inf_y                                       |      1 |       0 |        1 |
| tests/test_nextafter_.py                           | test_nextafter_rejects_expanding_self_                            |      1 |       0 |        1 |
| tests/test_outplace_fused_experts.py               | test_outplace_fused_experts_accuracy                              |      1 |       0 |        1 |
| tests/test_outplace_fused_experts.py               | test_outplace_fused_experts_does_not_modify_input                 |      1 |       0 |        1 |
| tests/test_lift_fresh.py                           | test_lift_fresh                                                   |      1 |       0 |        1 |
| tests/test_lift_fresh.py                           | test_lift_fresh_empty                                             |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py | test_nested_tensor_from_mask_left_aligned                         |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py | test_nested_tensor_from_mask_left_aligned_edge                    |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py           | test_replication_pad1d_backward                                   |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py           | test_replication_pad1d_backward_grad_output_dtype_mismatch        |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py           | test_replication_pad1d_backward_grad_input_takes_input_options    |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh                                                        |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_int_promote                                            |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_                                                       |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_special_values                                         |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh__integer_rejects                                       |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward                                               |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_registered_dispatch                           |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_special_values                                |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_noncontiguous                                 |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_empty                                         |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_fused_kernel_count                            |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce                                                     |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_large_key_space                                     |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_coalesced_input                                     |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_value_ranges                                        |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_nan_inf                                             |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_rejects_dense_input                                 |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_rejects_csr_input                                   |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test_coalesce_rejects_fp8_input                                   |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce                                                    |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_value_ranges                                       |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_nan_inf                                            |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_out                                                |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_dense_dims                                         |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_out_dense_dims                                     |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_rejects_coalesced_input                            |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_out_rejects_wrong_dtype_and_shape                  |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_rejects_dense_input                                |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_rejects_csr_input                                  |      1 |       0 |        1 |
| tests/test_coalesce.py                             | test__coalesce_rejects_fp8_input                                  |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_coo_plain                                                |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_coo_hybrid                                               |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_matches_values_formula                                   |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_empty                                                    |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_single_entry                                             |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_uncoalesced                                              |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_zero_values_still_count                                  |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_compressed_layouts                                       |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_compressed_batched                                       |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_compressed_zero_nnz                                      |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_dense_raises                                             |      1 |       0 |        1 |
| tests/test_nnz.py                                  | test_nnz_dispatch_stability                                       |      1 |       0 |        1 |
| tests/test_accuracy_utils.py                       | test_gems_log_prefix                                              |      1 |       0 |        1 |
| tests/test_accuracy_utils.py                       | test_gems_log_logger                                              |      1 |       0 |        1 |
| tests/test_values.py                               | test_accuracy_values_coo                                          |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_mutation_through_view                                 |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_strided_raises                                        |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_sparse_compressed                                     |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_unsupported_layouts_reject_like_native                |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_non_float_dtypes_alias                                |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_int_hybrid_alias                                      |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_requires_grad_nondifferentiable_contract              |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_sparse_requires_grad_view_contract                    |      1 |       0 |        1 |
| tests/test_values.py                               | test_values_dispatch_stability                                    |      1 |       0 |        1 |
| tests/test_multinomial.py                          | test_multinomial_with_replacement                                 |      1 |       0 |        1 |
| tests/test_multinomial.py                          | test_multinomial_with_replacement_1                               |      1 |       0 |        1 |
| tests/test_multinomial.py                          | test_multinomial_does_not_mutate_input                            |      1 |       0 |        1 |
| tests/test_multinomial.py                          | test_multinomial_without_replacement                              |      1 |       0 |        1 |
| tests/test_amax.py                                 | test_amax                                                         |      1 |       0 |        1 |
| tests/test_amax.py                                 | test_amax_backward                                                |      1 |       0 |        1 |
| tests/test_amax.py                                 | test_amax_backward_ties                                           |      1 |       0 |        1 |
| tests/test_amax.py                                 | test_amax_backward_registered_dispatch                            |      1 |       0 |        1 |
| tests/test_amax.py                                 | test_amax_backward_noncontiguous_and_nan                          |      1 |       0 |        1 |
| tests/test_amax.py                                 | test_amax_backward_single_kernel                                  |      1 |       0 |        1 |
| tests/test_max_pool1d.py                           | test_max_pool1d                                                   |      1 |       0 |        1 |
| tests/test_max_pool1d.py                           | test_max_pool1d_default_stride                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py    | test_upsample_nearest_exact1d_backward                            |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py    | test_upsample_nearest_exact1d_backward_with_scale                 |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py    | test_upsample_nearest_exact1d_backward_grad_input                 |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py    | test_upsample_nearest_exact1d_backward_empty                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py    | test_upsample_nearest_exact1d_backward_uint8                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d_backward.py    | test_upsample_nearest_exact1d_backward_invalid_size               |      1 |       0 |        1 |
| tests/test_eq.py                                   | test_eq                                                           |      1 |       0 |        1 |
| tests/test_eq.py                                   | test_eq_scalar                                                    |      1 |       0 |        1 |
| tests/test_eq.py                                   | test_eq_integer_precision                                         |      1 |       0 |        1 |
| tests/test_eq.py                                   | test_eq_scalar_integer_precision                                  |      1 |       0 |        1 |
| tests/test_eq.py                                   | test_eq_scalar_float_scalar                                       |      1 |       0 |        1 |
| tests/test_var_mean.py                             | test_var_mean                                                     |      1 |       0 |        1 |
| tests/test_cholesky_inverse.py                     | test_cholesky_inverse                                             |      1 |       0 |        1 |
| tests/test_cholesky_inverse.py                     | test_cholesky_inverse_upper                                       |      1 |       0 |        1 |
| tests/test_cholesky_inverse.py                     | test_cholesky_inverse_batch                                       |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_flash_attention                           |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_attention_legacy                          |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_attention_legacy_backward                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_attention_square_qk_even_mn               |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_attention_nonsquare_qk                    |      1 |       0 |        1 |
| tests/test_nansum.py                               | test_nansum                                                       |      1 |       0 |        1 |
| tests/test_nansum.py                               | test_nansum_dim                                                   |      1 |       0 |        1 |
| tests/test_nansum.py                               | test_nansum_dim_out                                               |      1 |       0 |        1 |
| tests/test_nansum.py                               | test_nansum_out                                                   |      1 |       0 |        1 |
| tests/test_nansum.py                               | test_nansum_edge                                                  |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add                                                          |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_complex                                                  |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_                                                         |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_tensor_scalar_                                           |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_scalar_tensor                                            |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_scalar_scalar                                            |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward                                                 |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_broadcast                                       |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_registered_dispatch                             |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_complex                                         |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_single_input                                    |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_mixed_dtype                                     |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_empty                                           |      1 |       0 |        1 |
| tests/test_add.py                                  | test_add_backward_fused_kernel_count                              |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d                                          |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_public                                   |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_out                                      |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_4d_input                                 |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_dispatch_kernels                         |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_out_4d_input                             |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_public_out_overload                      |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_public_out_overload_4d_input             |      1 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                 | test_adaptive_avg_pool3d_public_backward                          |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data                                |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_wide_support                   |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_out                            |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_special_values                 |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_unsupported_dtype              |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_invalid_dim                    |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_incompatible_output            |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_dense_inputs_rejected          |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test_sparse_softmax_backward_data_dispatch                        |      1 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py  | test_batch_norm_gather_stats_with_counts                          |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_csc                               |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_csc_batched                       |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_bsc                               |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_strided_ccol_1d                   |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim            |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_empty                             |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_zero_columns                      |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_input_not_mutated                 |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_rejects_non_column_compressed     |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_coo_falls_through_to_native       |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_dtype_of_index_storage            |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_dispatch_stability                |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_out_device_mismatch               |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_out_writes_and_returns_out        |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_out_resizes                       |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_out_dtype_mismatch                |      1 |       0 |        1 |
| tests/test_ccol_indices_copy.py                    | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed |      1 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py    | test_convolution_backward_overrideable                            |      1 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py    | test_convolution_backward_overrideable_out                        |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward                                  |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_out_of_bound                     |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_edge_coordinates                 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_all_out_of_bound                 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_accumulation                     |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_non_finite_grid                  |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_non_finite_grad_output           |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_float64                          |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_non_contiguous                   |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_empty                            |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_invalid_inputs                   |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_out                              |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_out_resize                       |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_out_resize_warns                 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_out_strided                      |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_out_dtype_mismatch               |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py          | test_cudnn_grid_sampler_backward_dispatch                         |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat                                                     |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_int_bool                                            |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_element_order                                       |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_transposed                                          |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_nan_inf                                             |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_default_offset                                      |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_backward                                            |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_backward_sum                                        |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_backward_non_contiguous_grad                        |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_backward_complex_sum                                |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_large_output_is_deterministic                       |      1 |       0 |        1 |
| tests/test_diagflat.py                             | test_diagflat_rejects_non_int_offset                              |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor                                          |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_views                                    |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_invalid_size                             |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_negative_dimension_message               |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_pin_memory_ignored                       |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_non_strided_layout_rejected              |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_dtype_matrix                         |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_resizes_mismatched_out               |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_non_contiguous_gapped                |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_transposed_view                      |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_complex_gapped                       |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_zero_size                            |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_cpu                                  |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_cpu_non_contiguous                   |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_zero_tensor_rejected                 |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_requires_grad_rejected               |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_meta                                 |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_negative_size                        |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_registered_dispatch_path                 |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_registered_dispatch_path             |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_dispatch_non_contiguous              |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_dispatch_complex                     |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_dispatch_complex_non_contiguous      |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_dispatch_zero_tensor_rejected        |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_downstream_dispatch                      |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_inplace_view_rejected                    |      1 |       0 |        1 |
| tests/test_efficientzerotensor.py                  | test_efficientzerotensor_out_dispatch_resize_growth               |      1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py           | test_fill_mem_eff_dropout_mask_                                   |      1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py           | test_fill_mem_eff_dropout_mask__value_range                       |      1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py           | test_fill_mem_eff_dropout_mask__inplace                           |      1 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py       | test_accuracy_fractional_max_pool3d_backward                      |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell                                            |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell_non_contiguous                             |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell_zero_sized                                 |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell_invalid_input                              |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell_complex_rejected                           |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell_autograd_graph                             |      1 |       0 |        1 |
| tests/test_gru_cell.py                             | test_accuracy_gru_cell_keyword_arguments                          |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_integral_exponent_boundaries                           |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_cpu_scalar_operand                                     |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_real_operands_complex_out                              |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_lazy_conjugation                                       |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp                                                        |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_dtype_promotion                                        |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_zero_dim_promotion                                     |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_broadcast_noncontiguous_and_empty                      |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_special_values                                         |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_complex                                                |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_out_alias_resize_and_stride                            |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_out_dtype_casting                                      |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_out_aliasing                                           |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_out_rejects_partial_overlap                            |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_out_rejects_device_mismatch                            |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_out_rejects_invalid_dtype                              |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_backward_int_exponent                                  |      1 |       0 |        1 |
| tests/test_ldexp.py                                | test_ldexp_backward_float_exponent                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_overlapping_output_rejected          |      0 |       1 |        1 |
| tests/test_where_self_out.py                       | test_where_uniform_condition_graph_reloads_inputs                 |      0 |       1 |        1 |
| tests/test_zeros_like.py                           | test_zeros_like_launch_core_dim_limit                             |      0 |       1 |        1 |
| tests/test_zeros_like.py                           | test_zeros_like_factory_capped_grid_exact                         |      0 |       1 |        1 |
| tests/test_zeros_like.py                           | test_zeros_like_ascend_review_options                             |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py            | test_cudnn_batch_norm_backward                                    |      0 |       1 |        1 |
| tests/test_acosh.py                                | test_acosh__fp8                                                   |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_flash_attention_ascend_dispatch           |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_attention_ascend_d256_gradients           |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py         | test_scaled_dot_product_attention_ascend_d256_cached_gradients    |      0 |       1 |        1 |
| TOTAL                                              |                                                                   |    362 |      10 |      372 |
