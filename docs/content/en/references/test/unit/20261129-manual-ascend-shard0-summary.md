|                                filepath                                |                                  function                                   | passed | failed | skipped | xfailed | SUBTOTAL |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | ------: | -------: |
| tests/test_convolution_overrideable_backward.py                        | test_convolution_overrideable_backward                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable_transposed                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov                                                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_atanh_backward.py                                           | test_atanh_backward                                                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_deg2rad_backward.py                                         | test_deg2rad_backward                                                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_deg2rad_backward.py                                         | test_deg2rad_backward_non_contiguous                                        |      0 |      1 |       0 |       0 |        1 |
| tests/test_fft.py                                                      | test_fft                                                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py                            | test__sparse_semi_structured_apply                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py                            | test_sparse_semi_structured_apply_dispatch                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform_mn                                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform_mn_scale                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform_mn_leading_dims                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_3d                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_2d                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_ragged_idx                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_and_nested_example.py                    | test_nested_from_padded_and_nested_example_zero_length                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_chalf.py                                                    | test_chalf_real                                                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py                        | test_convolution_backward_overrideable                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_convolution_backward_overrideable.py                        | test_convolution_backward_overrideable_out                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel                                                   |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_last_axis                                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_extremes                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_tie_cases                                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_round_trip                                        |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_float_zero_points                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_float_zero_points_tie_cases                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_float_zero_points_qscheme_differs                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out                                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out_matches_aten_out                              |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out_rejects_wrong_dtype                           |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_out_noncontiguous                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_zero_point_error_matches_native                   |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_accepts_valid_zero_points                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm                                                   |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_channels_last                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_empty                                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_zero_output_scale                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_bad_size                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out                                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out_mismatched_qparams                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out_resizes                                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out_storage_offset                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out_empty                                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out_wrong_dtype                                   |      0 |      1 |       0 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_out_wrong_device                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_tensor                                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_scalar                                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_out                                                        |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_scalar_out                                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_dim_none_keepdim_shape                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_maximum_reduction_one_valid                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_large_q_is_tiled                                           |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_gather_interpolations                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_noncontiguous_out                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_all_nan_and_path_boundaries                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_pad_packed_sequence.py                                      | test_pad_packed_sequence                                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_pad_packed_sequence.py                                      | test_pad_packed_sequence_padding                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_pdist_forward.py                                            | test_pdist_forward_pinf                                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_without_non_tensor_args                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_non_tensor_args                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_multiple_outputs                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_broadcasting                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_broadcasting2                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_predefined_out                                   |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_some_predefined_out1                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_some_predefined_out2                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_bool_input_and_output                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_manual_instantiation                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_nd_buffer                                        |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_different_stride_order                           |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_gsl                                                   |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_0d_task                                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_zero_sized_task_unary                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_zero_sized_task_binary                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_multithread                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_multiprocess                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_elementwise_tensor_tensor                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_elementwise_tensor_scalar                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_elementwise_broadcast                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_elementwise_mixed_real_complex                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_cross_tensor_tensor                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_cross_tensor_scalar                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_cross_broadcast                                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_complex_real_inputs_bypass                                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward                                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_value_gradient_mixed_dtype                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_double_backward                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_default_form                                           |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_dtype_conversion                                       |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_int_overload_keeps_input_dtype                         |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_out                                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_backward                                               |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_backward_hybrid                                        |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_backward_all_single                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_special_values                                         |      0 |      1 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_special_values_dtype_conversion                        |      0 |      1 |       0 |       0 |        1 |
| tests/test_randint.py                                                  | test_randint                                                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py                   | test_scaled_dot_product_efficient_attention_logsumexp                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_scales_with_nnz_not_dense_size                                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_edge_cases                                                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_amp_update_scale_.py                                        | test_amp_update_scale_                                                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_amp_update_scale_.py                                        | test_amp_update_scale__growth_walk                                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_amp_update_scale_.py                                        | test_amp_update_scale__backoff_then_recover                                 |      0 |      1 |       0 |       0 |        1 |
| tests/test_amp_update_scale_.py                                        | test_amp_update_scale__intervals                                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                               | test_special_modified_bessel_k1                                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad                                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power                                                           |      0 |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_negative                                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_special_values                                           |      0 |      1 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_rejects_unsupported_dtypes                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleNearest4D.test_nearest_zeros_4d_small                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleNearest4D.test_nearest_zeros_4d_medium                        |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleNearest4D.test_nearest_all_padding_modes                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleNearest4D.test_nearest_upsample                               |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleNearest4D.test_nearest_downsample                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleEdgeCases.test_grid_out_of_bounds_zeros                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleEdgeCases.test_grid_out_of_bounds_border                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleEdgeCases.test_nan_in_grid                                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleEdgeCases.test_align_corners_difference                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleEdgeCases.test_identity_grid                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small_align_corners         |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBilinear4D.test_bilinear_all_padding_modes                    |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBilinear4D.test_bilinear_upsample                             |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBilinear4D.test_bilinear_downsample                           |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBicubic4D.test_bicubic_zeros_4d_small                         |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleBicubic4D.test_bicubic_all_padding_modes                      |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSample5D.test_5d_nearest_zeros_small                                |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSample5D.test_5d_all_modes_padding                                  |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_1x1_minimum_size                            |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_2x2_small_size                              |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_4x4_small_size                              |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_256x256_large_size                          |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_512x512_very_large_size                     |      0 |      1 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_1024x1024_very_large_size                   |      0 |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_runs_candidate_once_per_selected_case                        |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_without_override_preserves_gems_dispatch                     |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_failure_cannot_be_recorded_as_passed                         |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_rejects_legacy_and_empty_case_plans                          |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_report_replaces_stale_data                                   |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_unknown_or_unexecuted_case_and_all_skip_cannot_pass                    |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_preflight_rejects_conflicting_cli_modes                                |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_profile_still_uses_shared_candidate_resolution                         |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_pytest_profile_plugin_dispatch                                         |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_benchmark_times_reference_and_live_override_separately                 |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_profile_invokes_kernel_returns_false_for_cpu_only                      |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_profile_invokes_kernel_returns_true_for_device_event                   |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_base_without_device_kernel_is_rejected                                 |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_base_with_device_kernel_is_accepted                                    |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_verify_base_invokes_kernel_caches_result                               |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_verify_base_invokes_kernel_caches_failure                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_benchmark_cannot_claim_an_unused_override                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_case_invokes_kernel_passes                                |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_case_no_kernel_records_false                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_all_cases_run_by_default                                  |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_failure_records_error                                     |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_legacy_fallback_invokes_kernel                            |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_legacy_fallback_no_kernel                                 |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_rejects_empty_case_plan                                   |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_passes_if_all_operators_have_kernel               |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_fails_if_any_operator_has_no_kernel               |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_fails_if_no_kernel                                |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_session_fails_if_no_records                               |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_does_not_downgrade_interrupt                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_preflight.py                                 | test_kernel_check_rejects_conflicting_cli_modes                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation_out                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_absolute.py                                                 | test_absolute                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_absolute.py                                                 | test_absolute_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_absolute.py                                                 | test_absolute__non_contiguous                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                             | test_adaptive_max_pool3d_backward                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_addmm_.py                                                   | test_addmm_                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_alpha_dropout_.py                                           | test_alpha_dropout_                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_archsinh.py                                                 | test_arcsinh_                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_atan.py                                                     | test_atan                                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_atan.py                                                     | test_atan_                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_batch_norm_no_update.py                                     | test_batch_norm_no_update                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                            | test_binary_cross_entropy_backward                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                            | test_binary_cross_entropy_backward_weighted                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_or_scalar_tensor.py                                 | test_bitwise_or_scalar_tensor                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_cauchy.py                                                   | test_cauchy_accuracy                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_cauchy.py                                                   | test_cauchy_out_accuracy                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_cauchy.py                                                   | test_cauchy_reproducibility                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_cauchy.py                                                   | test_cauchy_large_tensors                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_nnz                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_aliases_payload                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_default_uncoalesced            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_forwards_coalesced             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_out                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_registration_names             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_coo_tensor_with_dims_and_tensors.py                  | test_sparse_coo_tensor_with_dims_and_tensors_rejects_bad_layout             |      1 |      0 |       0 |       0 |        1 |
| tests/test_coalesced_.py                                               | test_coalesced_                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_coalesced_.py                                               | test_coalesced__toggle                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_coalesced_.py                                               | test_coalesced__invalid_layout                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_non_contiguous                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_zero_value                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_partial_dims                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_convolution_overrideable.py                                 | test_convolution_overrideable_out                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov_1d                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov_correction                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov_fweights                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov_aweights                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov_fweights_aweights                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_cov.py                                                      | test_cov_non_contiguous                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_deg2rad_backward.py                                         | test_deg2rad_backward_functional                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_addr_.py                                                    | test_addr_                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_accuracy                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_broadcast                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_non_contiguous                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty_raises                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_portable_abi                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order    |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_zero_out_features                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                               | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_backward                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_backward_expanded_grad                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_out                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py      | test_fake_quantize_per_channel_affine_cachemask_backward                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py      | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics     |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py      | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous      |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py      | test_fake_quantize_per_channel_affine_cachemask_backward_empty              |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_forward_only                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_single_bag                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_single_index                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_strided_weighted                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_mixed_indices_negative_padding                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_native_abi                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_ascend_short_bags                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_nonfinite_and_ties                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_empty_table                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_values                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_after_warmup                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_metadata                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_default                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_default_empty                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin                                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin_out                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_frac_.py                                                    | test_frac_                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py                  | test_functional_sym_constrain_range_for_size                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_float                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_duplicate                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_int                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_edge                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_negative_dim                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar_paths                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                                 | test_grid_sampler_3d_backward                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_hadamard_transform.py                                       | test_hadamard_transform                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                                 | test_hardtanh                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                                 | test_hardtanh_explicit                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                                 | test_hardtanh_out                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                                 | test_hardtanh_out_explicit                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                                 | test_hardtanh_special_values                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                                 | test_hardtanh_out_special_values                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_histc.py                                                    | test_accuracy_histc                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_histc.py                                                    | test_accuracy_histc_with_range                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_hypot_.py                                                   | test_hypot_                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_cat.py                                                      | test_cat                                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_cat.py                                                      | test_cat_empty_tensor                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_cat.py                                                      | test_cat_out_matches_reference                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_isinf.py                                                    | test_isinf                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_kron.py                                                     | test_kron                                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_le.py                                                       | test_le                                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_le.py                                                       | test_le_scalar                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_add_relu.py                                                 | test_add_relu                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_extremes                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor__extremes                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_edge                                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_1d_rejected                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_same_dim_rejected                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_unsupported_ord_rejected                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_out                                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_solve.py                                             | test_linalg_solve                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_solve.py                                             | test_linalg_solve_batched                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d_nan_inf                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward               |      1 |      0 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask          |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor_extremes                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_xor_scalar_tensor.py                                | test_bitwise_xor_scalar_tensor_bounds                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_forward                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_forward_no_indices                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_int_output_size                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_nan                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_ties                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_all_negative                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_mixed_sign                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_all_zero                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                     | test_bitwise_right_shift_                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                     | test_bitwise_right_shift__shapes                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                     | test_bitwise_right_shift__ranges                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                     | test_bitwise_right_shift__counts                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                     | test_bitwise_right_shift__broadcast                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                     | test_bitwise_right_shift__bools                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_non_float_input                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_float_zero_point_non_float_input          |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_bad_axis                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_cpu_qparams                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_multi_dim_qparams                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_short_qparams                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_integer_scales                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_unsupported_dtype                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_quantize_per_channel.py                                     | test_quantize_per_channel_rejects_out_of_range_zero_point                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift_                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__shapes                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__ranges                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__counts                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__broadcast                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_left_shift_.py                                      | test_bitwise_left_shift__bools                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num_                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_special_values_and_scalar_tensor_q                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_nanquantile.py                                              | test_nanquantile_errors                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                                   | test_native_channel_shuffle                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_select_backward.py                                   | test_nested_select_backward                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_select_backward.py                                   | test_nested_select_backward_1d_components                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_2d                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_1d                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_lengths                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                             | test_nested_view_from_jagged_copy_min_seqlen                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_nonzero_numpy.py                                            | test_nonzero_numpy                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal_functional.py                                        | test_normal_functional                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_xor.py                                                      | test_xor                                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_xor.py                                                      | test_xor_scalar                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_pdist_forward.py                                            | test_pdist_forward                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_pdist_forward.py                                            | test_pdist_forward_p1                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_pdist_forward.py                                            | test_pdist_forward_general_p                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_with_non_tensor_input                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_mismatch_input_num1                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_mismatch_input_num2                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_mismatch_input_num3                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_mismatch_output_num                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_missing_input_info                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_no_tensor_inputs1                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_no_tensor_inputs2                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_no_outputs1                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_no_outputs2                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_illegal_dtypes                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_function_schema_multiple_outputs                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_tensor_out                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_out                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_backward_                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_scalar_sliced_view                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_fill.py                                                     | test_fill_sliced_view_tensor                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_hybrid                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_rejects_out_of_range_dim                               |      1 |      0 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_rejects_zero_dim_input                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_rejects_dense_input                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu                                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad1d.py                                        | test_replication_pad1d                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad1d.py                                        | test_replication_pad1d_out                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_resize.py                                                   | test_resize                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_resize.py                                                   | test_resize_                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_float_                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_float_tensor                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_float                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_honors_generator                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                                   | test_normal_tensor_tensor                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                                   | test_rrelu_                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                                   | test_rrelu__custom_bounds                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                                   | test_rrelu__inplace                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                                   | test_rrelu__training                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                                   | test_rrelu__non_contiguous                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                                         | test_rwkv_mmsparsity                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py                   | test_scaled_dot_product_efficient_attention                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py                   | test_scaled_dot_product_efficient_attention_causal                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_two_                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_sigmoid.py                                                  | test_sigmoid                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sigmoid.py                                                  | test_sigmoid_                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_sigmoid.py                                                  | test_sigmoid_backward                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_sinc.py                                                     | test_sinc                                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sinc.py                                                     | test_sinc_                                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm                                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_sparse_pattern                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_uncoalesced_duplicate_indices                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_explicit_zero_values                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_non_contiguous_mat                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_zero_sized                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_low_density                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_device_mismatch                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_smm.py                                                      | test_smm_invalid_inputs                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_softshrink.py                                               | test_softshrink                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_softshrink.py                                               | test_softshrink_out                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_airy_ai.py                                          | test_special_airy_ai                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_airy_ai.py                                          | test_special_airy_ai_out                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                           | test_special_chebyshev_polynomial_w                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                           | test_special_chebyshev_polynomial_w_out_of_domain                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                           | test_special_chebyshev_polynomial_w_out                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                            | test_special_legendre_polynomial_p                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                            | test_special_legendre_polynomial_p_various_n                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py                               | test_special_modified_bessel_k1_out                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_config_round_trip                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_benchmark_round_trip                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_reload_existing_db_via_automap                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sql_persistent_model.py                                     | test_blob_mode_round_trip                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_near_mode                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_away_from_mode                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_small_output                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_mismatched_dtype_raises                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_standard_gamma_grad.py                                      | test_standard_gamma_grad_integer_dtype_raises                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_swiglu.py                                                   | test_swiglu                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                             | test_matrix_power_out                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                                     | test_thnn_fused_lstm_cell                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py                                     | test_thnn_fused_lstm_cell_with_bias                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_value_ranges                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_out                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_out_value_ranges                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_non_contiguous                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_empty                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_backward                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg_view_copy.py                                            | test_neg_view_copy_rejects_non_tensor                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleValidation.test_invalid_input_dimensions                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleValidation.test_invalid_mode                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleValidation.test_invalid_padding_mode                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleValidation.test_bicubic_5d_not_supported                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSample5D.test_5d_bicubic_not_supported                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_out                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_scalar                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_scalar_                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_scalar_tensor                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_dispatch                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_true_divide.py                                              | test_true_divide_tensor_inplace_dispatch                                    |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_report_conversion_requires_platform_identity                           |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_environment_snapshot_records_model_resolution_controls                 |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_operator_yaml_compiles_shape_dispatch_and_benchmark_contract           |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mul_operator_yaml_compiles_broadcast_and_scalar_variants               |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mul_shape_loader_aligns_optional_rhs_before_count                      |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mul_executor_uses_variant_specific_tensor_and_scalar_arguments         |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mul_keeps_legacy_contract_dispatch                                     |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_route_platform_matches_default_manifest_catalog                        |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mm_executor_resolves_route_before_tuner_lookup                         |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mm_executor_keeps_non_adapted_route_out_of_model_binding               |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_worker_routes_actual_tensors_once_before_binding                       |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_hopper_atomic_splitk_is_a_model_route                                  |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_operator_yaml_rejects_device_placement_policy                          |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_operator_yaml_rejects_arbitrary_invocation                             |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_shared_safe_references_cover_fields_shapes_and_invoke_args             |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_shared_safe_references_reject_forward_dependencies_and_calls           |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_operator_yaml_rejects_unknown_identity_namespace                       |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_public_operator_resolution_reports_missing_callable                    |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_load_new_shape_spec_with_optional_count                                |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_load_legacy_shape_desc_without_count                                   |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_shape_validation_is_strict                                             |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_variant_resolution_follows_public_mm_priority                          |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mm_variant_filter_is_deferred_until_tensor_routing                     |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_mm_parent_percentage_limit_applies_to_raw_recipes                      |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_percentage_shape_limit_rejects_zero_resolved_shapes                    |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_max_shapes_parser_accepts_counts_and_percentages                       |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_max_shapes_parser_rejects_invalid_limits                               |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_count_sort_requires_count                                              |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_random_sort_is_reproducible                                            |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_cli_defaults_and_sort_parser                                           |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_intermediate_cleanup_is_strictly_scoped_to_run_directory               |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_merge_sqlite_shards_preserves_existing_rows                            |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_write_outputs_keeps_structured_jsonl_and_flat_csv                      |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_worker_success_and_failure_rows_use_platform_key                       |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_generic_scheduler_prepares_cases_from_operator_yaml                    |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_public_batch_api_returns_input_order_and_fail_fast_state               |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_public_batch_api_rejects_unknown_or_misaligned_input_dtypes            |      0 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_pretune.py                                         | test_sqlite_url_classification                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64                                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_shapes                                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_dtypes                                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_dst_types                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_scale_alg                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_block_sizes                                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_batched_input                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_correctness_boundary_blocks                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_scale_shape                                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_should_use_triton_returns_bool                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_pick_rows_valid                                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_plan_reuse                                                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_plan_repr                                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_plan_shape_mismatch_raises                                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_invalid_dst_type_raises                                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_invalid_scale_alg_raises                                               |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_invalid_block_size_raises                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_invalid_round_mode_raises                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_invalid_axis_raises                                                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_1d_input_raises                                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_non_contiguous_input                                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_output_dtype_fp8_e4m3                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_output_dtype_fp8_e5m2                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_output_shape                                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                     | test_output_device                                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_hygon_alignment                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_large_float64                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_mthreads_launch                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_iluvatar_max                                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_iluvatar_masked_indices                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_get_scheduler_metadata.py                                   | test_scheduler_metadata_correctness                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_chalf.py                                                    | test_chalf_complex                                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_2d                                                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_2d_keepdim                                                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_batch                                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_batch_nondefault_dim                                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_dtype_param                                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_large                                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_quantized_batch_norm.py                                     | test_quantized_batch_norm_bad_dtype                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                                        | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_dtype_conversion_float64                               |      0 |      0 |       1 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_rejects_dtype_in_default_form                          |      0 |      0 |       1 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_rejects_fp8_in_default_form                            |      0 |      0 |       1 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test__sparse_softmax_rejects_half_to_float                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test__sparse_softmax.py                                          | test_sparse_softmax_dispatch                                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py                   | test_special_shifted_chebyshev_polynomial_w                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py                   | test_special_shifted_chebyshev_polynomial_w_n_out_of_range                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_2048x2048_extreme_large_size                |      0 |      0 |       1 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_4096x4096_extreme_large_size                |      0 |      0 |       1 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_5d_64x64x64_large_size                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_grid_sample.py                                              | TestGridSampleExtremeSizes.test_5d_128x128x128_very_large_size              |      0 |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                      | test_accuracy_adaptive_max_pool3d_empty_output                              |      0 |      0 |       0 |       1 |        1 |
| TOTAL                                                                  |                                                                             |    317 |    136 |      89 |       1 |      543 |
|                                filepath                                |                                function                                | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_unfold_backward.py                                          | test_unfold_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test__linalg_det.py                                              | test_accuracy_linalg_det                                               |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial                                                          |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_large_count                                              |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_varying_prob                                             |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_edge_probs                                               |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_zero_count                                               |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa                                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_transposed_input                            |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_vec                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_vec_requires_one_size                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_rejects_invalid_dim                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_rejects_scalar_input                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_rejects_dense_input                           |      1 |      0 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py                            | test_upsample_trilinear3d_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                       | test_bitwise_and_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                       | test_bitwise_and_tensor_                                               |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs                                                               |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_                                                              |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_update_stats.py                                  | test_batch_norm_update_stats                                           |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2                                                      |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2                                                              |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2_                                                             |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                               | test_ior_tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_lift.py                                                     | test_lift                                                              |      1 |      0 |       0 |        1 |
| tests/test_lift.py                                                     | test_lift_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_lift.py                                                     | test_lift_low_precision                                                |      1 |      0 |       0 |        1 |
| tests/test_lift.py                                                     | test_lift_out_low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_quantized_gru.py                                            | test_quantized_gru_packed_data                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_driver_checked_before_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p                                                             |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_                                                            |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp                                                      |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_autograd_chain                              |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_negative_and_middle_dim                     |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_wide_range                                  |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_zero_length                                 |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_scalar_input                                |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                             | test_logcumsumexp_backward_use_gems_entry                              |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                                 | test_logspace                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill                                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_                                                      |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                              | test_masked_fill_scalar_                                               |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices_backward                                  |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum                                                           |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_1d                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_1d_dilation                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_2d                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_large_kernel                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_2d_dilation                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_2d_asymmetric                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_3d                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_3d_dilation                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_1d_asymmetric                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_3d_asymmetric                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_channel_counts_2d                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_channel_counts_1d_3d                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_pointwise_escape                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_scalar_params                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_output_shape                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_output_shape_grid                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_non_contiguous_input                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_non_contiguous_weight                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_interface                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_edge_cases                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                                        | test_cudnn_convolution_invalid_ndim                                    |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_                                                      |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_fast                                                  |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp                                                             |      1 |      0 |       0 |        1 |
| tests/test_heaviside.py                                                | test_heaviside_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_heaviside.py                                                | test_heaviside_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_                                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_nan                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_inf                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_finfo_extremes                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_y                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_x                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_nan_y                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_scalar_inf_y                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_rejects_expanding_self_                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor_empty                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis                                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_int_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_intlist_overload                                         |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_identity                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_result_aliases_input                                     |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_non_contiguous_input                                     |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_empty_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_autograd                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_out_of_range                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_destination_out_of_range                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_length_mismatch                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_repeated_axis                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                                 | test_moveaxis_0d_out_of_range                                          |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                                     | test_norm                                                              |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                                     | test_norm_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_norm.py                                                     | test_norm_scalaropt_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                      | test_rms_norm_w8a16_int8                                               |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                      | test_rms_norm_w8a16_int8_ragged_shapes                                 |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                                  | test_softmax_wide_inner_row                                            |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                                  | test_softmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                                  | test_softmax_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                                  | test_softmax_backward_out                                              |      1 |      0 |       0 |        1 |
| tests/test_softmax.py                                                  | test_softmax_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                         | test_special_gammainc                                                  |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                         | test_special_gammainc_boundary_x_zero                                  |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                         | test_special_gammainc_boundary_a_one                                   |      1 |      0 |       0 |        1 |
| tests/test_special_gammainc.py                                         | test_special_gammainc_boundary_large_x                                 |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                                     | test_asin                                                              |      1 |      0 |       0 |        1 |
| tests/test_asin.py                                                     | test_asin_                                                             |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors                                             |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_int_bool                                    |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_zero_sized                                  |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_element_order                               |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_empty_list                                  |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_nan_inf                                     |      1 |      0 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_rejects_non_tensor_element                  |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve                                                          |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_batch                                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_out_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_pivots_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d                                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_geometry                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_int_vs_triple_args                            |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_unbatched_input                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_out                                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_out_unbatched                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_empty_output                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_empty_batch                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_zero_in_channels                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                                      | test_slow_conv_dilated3d_invalid_arguments                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_alpha_types                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_bias_shape                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_special_values                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_out                                    |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual                                               |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_alias                                         |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_level                                         |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_float_dtypes                              |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_no_active_level                               |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_shape_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_double_dual_rejected                          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_dispatch_stability                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_requires_grad_primal                          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_reentry_guard_requires_inference_mode         |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_inference_mode                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override        |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                               | test_accuracy__make_dual_registration_wiring                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py                      | test_batch_norm_gather_stats_with_counts                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_invalid_grid                                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_out_dtype_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_square_qk_even_mn                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_nonsquare_qk                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_uint8_and_layout                            |      0 |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_out                                         |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax                                               |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_int_conversion                                |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_int_default_dtype                             |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_special_values                                |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_int_special_values                            |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_backward                                      |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_empty_input                                   |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_uncoalesced_input                             |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_out                                           |      0 |      1 |       0 |        1 |
| tests/test__sparse_log_softmax.py                                      | test_sparse_log_softmax_dispatch                                       |      0 |      1 |       0 |        1 |
| tests/test_addbmm_.py                                                  | test_accuracy_addbmm_                                                  |      0 |      1 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_fused_kernel_count                                   |      0 |      1 |       0 |        1 |
| tests/test_quantized_gru.py                                            | test_quantized_gru                                                     |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_linalg_svd_full_matrices                                          |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_linalg_svd_reduced                                                |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_linalg_svd_batched                                                |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_linalg_svd_orthonormal                                            |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_full_matrices                                         |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_reduced                                               |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_batched                                               |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_compute_uv_false                                      |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_orthonormal                                           |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test__linalg_svd_driver                                                |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward                                      |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward_matches_native                       |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward_s_only                               |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward_none_grads                           |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward_noncontiguous                        |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward_repeated_values_nan                  |      0 |      1 |       0 |        1 |
| tests/test_linalg_svd.py                                               | test_accuracy_linalg_svd_backward_forward_unchanged                    |      0 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward                                                    |      0 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_expanded_grad                                      |      0 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_special_values                                     |      0 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_matches_aten_rounding                              |      0 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_via_torch_dispatch                                 |      0 |      1 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_fused_kernel_count                                 |      0 |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_backward_                                             |      0 |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_inplace_version                                       |      0 |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_lower_tail                                            |      0 |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_no_repeated_blocks                                    |      0 |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_far_left_tail                                         |      0 |      1 |       0 |        1 |
| tests/test_exponential_.py                                             | test_exponential_consecutive_calls_advance_generator                   |      0 |      1 |       0 |        1 |
| tests/test_nextafter_.py                                               | test_nextafter_zero_boundary                                           |      0 |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor                                  |      0 |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor_noncontiguous                    |      0 |      1 |       0 |        1 |
| tests/test_make_per_tensor_quantized_tensor.py                         | test_make_per_tensor_quantized_tensor_out                              |      0 |      1 |       0 |        1 |
| tests/test_special_gammainc.py                                         | test_special_gammainc_broadcast                                        |      0 |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_mixed_dtype                                 |      0 |      1 |       0 |        1 |
| tests/test_flatten_dense_tensors.py                                    | test_flatten_dense_tensors_single_non_contiguous                       |      0 |      1 |       0 |        1 |
| tests/test_lu_solve.py                                                 | test_lu_solve_dtype_mismatch                                           |      0 |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_reference                              |      0 |      1 |       0 |        1 |
| tests/test_cudnn_convolution_add_relu.py                               | test_cudnn_convolution_add_relu_invalid_ndim                           |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                            | test_rowwise_prune                                                     |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                            | test_rowwise_prune_all_kept                                            |      0 |      1 |       0 |        1 |
| tests/test_rowwise_prune.py                                            | test_rowwise_prune_none_kept                                           |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler                                                |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_non_contiguous                                 |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_nan_inf_grid                                   |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_special_values                                 |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_out                                            |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_out_resize                                     |      0 |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                                       | test_cudnn_grid_sampler_out_strided                                    |      0 |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor                                                       |      0 |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_int_dtypes                                            |      0 |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_multidim                                              |      0 |      1 |       0 |        1 |
| tests/test_hash_tensor.py                                              | test_hash_tensor_scalar                                                |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_flash_attention                                |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_flash_attention_ascend_dispatch                |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_legacy                               |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_legacy_backward                      |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_ascend_d256_gradients                |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_ascend_d256_cached_gradients         |      0 |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                             | test_accuracy_underscore_sobol_engine_draw                             |      0 |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                             | test_accuracy_underscore_sobol_engine_draw_with_offset                 |      0 |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                             | test_accuracy_underscore_sobol_engine_draw_edge_cases                  |      0 |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                             | test_accuracy_underscore_sobol_engine_draw_large                       |      0 |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                                    | test_upsample_lanczos2d_aa_dispatch                                    |      0 |      0 |       1 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_rejects_unsupported_dtype                     |      0 |      0 |       1 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_rejects_invalid_dtype_param                   |      0 |      0 |       1 |        1 |
| tests/test__sparse_log_softmax.py                                      | test__sparse_log_softmax_rejects_half_to_float                         |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_special_values                                   |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_storage_offset                                   |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_fallback                                         |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_scalar_delegates                                 |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_metadata_delegates                               |      0 |      0 |       1 |        1 |
| tests/test_exponential_.py                                             | test_exponential_race_matches_categorical                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_rejects_mismatched_k_before_launch                  |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_valid_dimensions_match_reference                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_matches_fp64_and_keeps_default_configs              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_linear_registered_aten_path                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_linear_capture_and_two_replays                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_parameter_metadata_and_values_preserved                           |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_public_selection_exclusion_branches                               |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_selection_metadata_rejections                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_numerical_boundaries                                        |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                             | test_tuned_nonfinite_inputs                                            |      0 |      0 |       1 |        1 |
| TOTAL                                                                  |                                                                        |    180 |     78 |      20 |      278 |
