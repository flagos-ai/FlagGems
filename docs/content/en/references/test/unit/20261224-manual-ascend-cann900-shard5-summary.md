|                        filepath                         |                                function                                 | passed | skipped | xfailed | SUBTOTAL |
| ------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | ------: | ------: | -------: |
| tests/core/test_override_name_mismatch.py               | test_unused_overrides_lists_injected_but_never_called                   |      1 |       0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py               | test_unused_overrides_empty_once_the_candidate_runs                     |      1 |       0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py               | test_unused_overrides_ignores_programmatic_overrides                    |      1 |       0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py               | test_report_is_withheld_when_an_override_name_did_not_match             |      1 |       0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py               | test_report_writer_is_untouched_when_every_override_matched             |      1 |       0 |       0 |        1 |
| tests/core/test_override_name_mismatch.py               | test_non_timing_modes_do_not_treat_overrides_as_mistakes                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual                                                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_alias                                          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_level                                          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_non_float_dtypes                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_no_active_level                                |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_shape_mismatch                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_non_contiguous                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_double_dual_rejected                           |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_dispatch_stability                             |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_requires_grad_primal                           |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_reentry_guard_requires_inference_mode          |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_inference_mode                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override         |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                | test_accuracy__make_dual_registration_wiring                            |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_non_dual                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_level_ignored_for_non_dual                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_non_contiguous                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_offset_and_expanded                          |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_transposed                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_dual_level0                                  |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_invalid_level_for_dual                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_dual_level_is_scoped                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_dual_strided                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_requires_grad                                |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_no_grad_mode                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_inference_tensor                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_mutation_through_view                        |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_mutation_through_tangent                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_dispatch_stability                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_return_structure                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_vf_binding                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_dual_dtype_behavior                          |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_empty_and_size_one                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                              | test_accuracy__unpack_dual_registry_wiring                              |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_forward                               |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_forward_no_indices                    |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_int_output_size                       |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_nan                                   |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_ties                                  |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_all_negative                          |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_mixed_sign                            |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_all_zero                              |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv                                                            |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_out                                                        |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_backward                                                   |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_backward_registered_dispatch                               |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_backward_broadcast                                         |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_backward_single_input                                      |      1 |       0 |       0 |        1 |
| tests/test_addr_.py                                     | test_addr_                                                              |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                      | test_amin                                                               |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_                                                              |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_backward                                                      |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_backward_ties                                                 |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_backward_registered_dispatch                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_backward_noncontiguous_and_nan                                |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange                                                             |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange_start_dtype_inference                                       |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange_start_float_args_follow_default_dtype                       |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax                                                             |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_non_inner_padding                                           |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                    | test_ascend_core_count_is_cached_per_tensor_device                      |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                    | test_ascend_core_count_uses_runtime_for_an_unindexed_device             |      1 |       0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                    | test_ascend_core_count_keeps_the_callers_fallback                       |      1 |       0 |       0 |        1 |
| tests/test_atleast_1d.py                                | test_atleast_1d                                                         |      1 |       0 |       0 |        1 |
| tests/test_atleast_1d.py                                | test_atleast_1d_nan_inf                                                 |      1 |       0 |       0 |        1 |
| tests/test_bartlett_window.py                           | test_bartlett_window                                                    |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py          | test_binary_cross_entropy_with_logits                                   |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py          | test_binary_cross_entropy_with_logits_mean                              |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py          | test_binary_cross_entropy_with_logits_sum                               |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py          | test_binary_cross_entropy_with_logits_weight                            |      1 |       0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py          | test_binary_cross_entropy_with_logits_pos_weight                        |      1 |       0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                         | test_bitwise_or_scalar                                                  |      1 |       0 |       0 |        1 |
| tests/test_blackman_window.py                           | test_blackman_window                                                    |      1 |       0 |       0 |        1 |
| tests/test_blackman_window.py                           | test_blackman_window_periodic                                           |      1 |       0 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_cpu                                                    |      1 |       0 |       0 |        1 |
| tests/test_cdist.py                                     | test_cdist                                                              |      1 |       0 |       0 |        1 |
| tests/test_cdist.py                                     | test_cdist_batched_mm                                                   |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                  | test_channel_shuffle_backward                                           |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                  | test_backward_real_dispatch                                             |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                  | test_backward_uses_gems_compute                                         |      1 |       0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                  | test_backward_keeps_first_order_contract                                |      1 |       0 |       0 |        1 |
| tests/test_clamp_nan.py                                 | test_clamp_scalar_nonfinite_contract                                    |      1 |       0 |       0 |        1 |
| tests/test_clamp_nan.py                                 | test_clamp_tensor_bound_nonfinite_contract                              |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_index_layouts                                     |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_index_layouts                                 |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy                                                   |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out                                               |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_spec_shapes                                       |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_spec_shapes                                   |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_value_ranges                                      |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_value_ranges                                  |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_empty_bsr                                         |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_empty_bsr                                     |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_unchecked_uncoalesced                             |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_unchecked_uncoalesced                         |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_nan_inf_values                                    |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_negative_dense                                    |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_negative_csc                                      |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_negative_coo                                      |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_negative_non_tensor                               |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_negative_dense                                |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_negative_coo                                  |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_negative_wrong_dtype                          |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_noncontiguous_source                              |      1 |       0 |       0 |        1 |
| tests/test_col_indices_copy.py                          | test_col_indices_copy_out_noncontiguous_out                             |      1 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                           | test_constant_pad_nd                                                    |      1 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                           | test_constant_pad_nd_non_contiguous                                     |      1 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                           | test_constant_pad_nd_zero_value                                         |      1 |       0 |       0 |        1 |
| tests/test_constant_pad_nd.py                           | test_constant_pad_nd_partial_dims                                       |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_cpu_reference                            |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_grid_stride                              |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_large_window                             |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward                                          |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_multi_channel                            |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_every_channel_written                    |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_empty_input_zeroes_parameter_grads       |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_empty_input_no_bias                      |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_noncontiguous_grad                       |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_rejects_bad_weight                       |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_autograd_path                            |      1 |       0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_partial_grad_request                     |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution                                                        |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_empty_batch                                            |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_noncontiguous_input                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_noncontiguous_weight                                   |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_spatial_rank                                           |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_ascend_large_grid                                      |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_ascend_grouped_channel_tiles                           |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_depthwise                                              |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_transposed                                             |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_bias_is_optional                                       |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_non_positive_groups                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_input_channel_mismatch                                 |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_groups_do_not_divide_channels                          |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_empty_weight                                           |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_bias_shape_mismatch                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_rank_mismatch                                          |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_non_positive_stride                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_non_positive_dilation                                  |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_negative_padding                                       |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_output_padding_too_large                               |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_kernel_larger_than_padded_input                        |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_dilated_kernel_larger_than_input                       |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_rejects_complex                                        |      1 |       0 |       0 |        1 |
| tests/test_convolution.py                               | test_convolution_autograd_input_is_detached                             |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign                                                           |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_out                                                       |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_byte                                                      |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_value_ranges                                              |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_out_value_ranges                                          |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign__value_ranges                                             |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_params                                                    |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_out_params                                                |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign__params                                                   |      1 |       0 |       0 |        1 |
| tests/test_copysign.py                                  | test_copysign_broadcast                                                 |      1 |       0 |       0 |        1 |
| tests/test_cross.py                                     | test_cross                                                              |      1 |       0 |       0 |        1 |
| tests/test_cross.py                                     | test_cross_default_dim                                                  |      1 |       0 |       0 |        1 |
| tests/test_cross.py                                     | test_cross_noncontiguous_input_and_out                                  |      1 |       0 |       0 |        1 |
| tests/test_cross.py                                     | test_cross_rejects_different_input_ranks                                |      1 |       0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                 | test_cudnn_batch_norm_backward_multi_tile                               |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod                                                            |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_dtype                                                      |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_low_precision_multitile                                    |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace                                                    |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace_long_row_int16                                     |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace_low_precision_multitile                            |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace_non_contiguous                                     |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace_non_contiguous_tile_boundary                       |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace_dtype_mismatch                                     |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_inplace_bool_unsupported                                   |      1 |       0 |       0 |        1 |
| tests/test_cumprod.py                                   | test_cumprod_backward                                                   |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy                                               |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_non_contiguous                                |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_empty                                         |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_empty_non_contiguous                          |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_zero_dim                                      |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_single_element                                |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_autograd_contract                             |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_dispatch_stability                            |      1 |       0 |       0 |        1 |
| tests/test_detach_copy.py                               | test_accuracy_detach_copy_neg_view                                      |      1 |       0 |       0 |        1 |
| tests/test_digamma.py                                   | test_digamma                                                            |      1 |       0 |       0 |        1 |
| tests/test_digamma.py                                   | test_digamma_byte                                                       |      1 |       0 |       0 |        1 |
| tests/test_digamma.py                                   | test_digamma_int_rejects_inplace                                        |      1 |       0 |       0 |        1 |
| tests/test_digamma.py                                   | test_digamma_value_ranges                                               |      1 |       0 |       0 |        1 |
| tests/test_digamma.py                                   | test_digamma_params                                                     |      1 |       0 |       0 |        1 |
| tests/test_digamma.py                                   | test_digamma_broadcast                                                  |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward                                                       |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward_functional                                            |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward_negative_denominator                                  |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward_non_contiguous                                        |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward_broadcast                                             |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward_zero_denominator                                      |      1 |       0 |       0 |        1 |
| tests/test_div_backward.py                              | test_div_backward_use_gems_entry                                        |      1 |       0 |       0 |        1 |
| tests/test_dunder_or.py                                 | test_dunder_or                                                          |      1 |       0 |       0 |        1 |
| tests/test_dunder_or.py                                 | test_dunder_or_scalar                                                   |      1 |       0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py | test_embedding_bag_per_sample_weights_backward                          |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq                                                                 |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_scalar                                                          |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_integer_precision                                               |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_scalar_integer_precision                                        |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_scalar_float_scalar                                             |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_range                                                           |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_broadcast                                                       |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_special_values                                                  |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_scalar_range                                                    |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_scalar_wrapped_number                                           |      1 |       0 |       0 |        1 |
| tests/test_eq.py                                        | test_eq_scalar_special_values                                           |      1 |       0 |       0 |        1 |
| tests/test_expand_copy.py                               | test_expand_copy                                                        |      1 |       0 |       0 |        1 |
| tests/test_expand_copy.py                               | test_expand_copy_same_shape                                             |      1 |       0 |       0 |        1 |
| tests/test_expand_copy.py                               | test_expand_copy_spec_targets                                           |      1 |       0 |       0 |        1 |
| tests/test_expand_copy.py                               | test_expand_copy_empty_target                                           |      1 |       0 |       0 |        1 |
| tests/test_expand_copy.py                               | test_expand_copy_rejects_invalid_targets                                |      1 |       0 |       0 |        1 |
| tests/test_expand_copy.py                               | test_expand_copy_noncontiguous_input                                    |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine                          |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine_multi_dim                |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine_half_to_even             |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine.py          | test_accuracy_fake_quantize_per_channel_affine_empty                    |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout_                                             |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__identity                                    |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__p_one_special_values                        |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__p_one_strided                               |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__empty_returns_input                         |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__noncontiguous                               |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__invalid_probability                         |      1 |       0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                    | test_feature_alpha_dropout__requires_two_dimensions                     |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward                                           |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_dim_sweep                                 |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_cpu_oracle                                |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_saved_state_arithmetic_range              |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_empty_gems_cpu_oracle                     |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_cudnn_attention_backward                        |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_efficient_attention_backward                                       |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_efficient_attention_backward                    |      1 |       0 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_flash_attention_backward                        |      1 |       0 |       0 |        1 |
| tests/test_fmin.py                                      | test_fmin                                                               |      1 |       0 |       0 |        1 |
| tests/test_fmin.py                                      | test_fmin_out                                                           |      1 |       0 |       0 |        1 |
| tests/test_fmin.py                                      | test_fmin_backward                                                      |      1 |       0 |       0 |        1 |
| tests/test_fmin.py                                      | test_fmin_backward_nan_tie_and_strided                                  |      1 |       0 |       0 |        1 |
| tests/test_fmin.py                                      | test_fmin_backward_single_input_and_dispatch                            |      1 |       0 |       0 |        1 |
| tests/test_fmin.py                                      | test_fmin_nan_forward                                                   |      1 |       0 |       0 |        1 |
| tests/test_fractional_max_pool3d.py                     | test_accuracy_fractional_max_pool3d                                     |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__basic                                               |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__options                                             |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__grad_scale                                          |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__found_inf                                           |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__empty                                               |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__mixed_empty_and_nonempty                            |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__mismatched_list_lengths                             |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__mismatched_tensor_properties                        |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__later_entry_bad_dtype_or_device                     |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__later_entry_bad_state_step                          |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__multi_tensor                                        |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__transposed_parity                                   |      1 |       0 |       0 |        1 |
| tests/test_fused_adagrad_.py                            | test_fused_adagrad__internal_overlap_rejected                           |      1 |       0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py            | test_fused_moving_avg_obs_fq_helper                                     |      1 |       0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py            | test_fused_moving_avg_obs_fq_helper_rejects_non_fp32                    |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu                                                               |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_backward                                                      |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_                                                              |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_ascend_config                                                 |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_tile_boundaries                                               |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_finite_edge_accuracy                                          |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_layout_and_storage                                            |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_public_api_accuracy                                           |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_forward_backward_against_autograd                             |      1 |       0 |       0 |        1 |
| tests/test_gelu.py                                      | test_gelu_more_than_65535_tiles                                         |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                  | test_grid_sampler_3d_backward                                           |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor_                                                         |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor__byte                                                    |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor__float_range                                             |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor__int_range                                               |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor__broadcast                                               |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor__small_shapes_float                                      |      1 |       0 |       0 |        1 |
| tests/test_gt_tensor_.py                                | test_gt_tensor__same_value_extremes                                     |      1 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                  | test_hardtanh                                                           |      1 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                  | test_hardtanh_explicit                                                  |      1 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                  | test_hardtanh_out                                                       |      1 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                  | test_hardtanh_out_explicit                                              |      1 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                  | test_hardtanh_special_values                                            |      1 |       0 |       0 |        1 |
| tests/test_hardtanh.py                                  | test_hardtanh_out_special_values                                        |      1 |       0 |       0 |        1 |
| tests/test_histc.py                                     | test_accuracy_histc                                                     |      1 |       0 |       0 |        1 |
| tests/test_histc.py                                     | test_accuracy_histc_with_range                                          |      1 |       0 |       0 |        1 |
| tests/test_igamma_.py                                   | test_igamma_                                                            |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add                                                          |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_contiguous_suffix                                        |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_                                                         |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_inplace_contiguous_suffix                                |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_invalid_index                                            |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_empty_index                                              |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_repeated_indices                                         |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_graph_replay                                             |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_short_invalid_preserves_input                            |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_multiblock_bounds                                        |      1 |       0 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_backward                                                 |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test_indices_copy                                                       |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test_indices_copy_empty                                                 |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test_indices_copy_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test__indices_copy                                                      |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test__indices_copy_empty                                                |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test__indices_copy_out                                                  |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test__indices_copy_out_noncontiguous_out                                |      1 |       0 |       0 |        1 |
| tests/test_indices_copy.py                              | test__indices_copy_noncoo_layout_raises_not_implemented                 |      1 |       0 |       0 |        1 |
| tests/test_irshift.py                                   | test_irshift                                                            |      1 |       0 |       0 |        1 |
| tests/test_irshift.py                                   | test_irshift_edge_cases                                                 |      1 |       0 |       0 |        1 |
| tests/test_isnan.py                                     | test_isnan                                                              |      1 |       0 |       0 |        1 |
| tests/test_isnan.py                                     | test_isnan_backward_non_differentiable                                  |      1 |       0 |       0 |        1 |
| tests/test_kron.py                                      | test_kron                                                               |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                     | test_less_                                                              |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                     | test_less_scalar_                                                       |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                     | test_less__low_precision                                                |      1 |       0 |       0 |        1 |
| tests/test_less_.py                                     | test_less_scalar__low_precision                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_householder_product.py                | test_linalg_householder_product                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_householder_product.py                | test_linalg_householder_product_batched                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu.py                                 | test_linalg_lu                                                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_lu.py                                 | test_linalg_lu_out                                                      |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_edge                                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_1d_rejected                                                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_same_dim_rejected                                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_unsupported_ord_rejected                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_out                                                                |      1 |       0 |       0 |        1 |
| tests/test_linalg_solve.py                              | test_linalg_solve                                                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_solve.py                              | test_linalg_solve_batched                                               |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                           | test_linear_backward                                                    |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                           | test_linear_backward_grad_input_only                                    |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                           | test_linear_backward_grad_weight_only                                   |      1 |       0 |       0 |        1 |
| tests/test_linear_backward.py                           | test_linear_backward_grad_bias_only                                     |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                | test_log_normal                                                         |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                | test_log_normal_params                                                  |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                | test_log_normal_moments                                                 |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                | test_log_normal_moments_large_std                                       |      1 |       0 |       0 |        1 |
| tests/test_log_normal.py                                | test_log_normal_large_shapes                                            |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp                                                       |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward                                              |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_autograd_chain                               |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_non_contiguous                               |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_negative_and_middle_dim                      |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_wide_range                                   |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_zero_length                                  |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_scalar_input                                 |      1 |       0 |       0 |        1 |
| tests/test_logcumsumexp.py                              | test_logcumsumexp_backward_use_gems_entry                               |      1 |       0 |       0 |        1 |
| tests/test_logit_backward.py                            | test_logit_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_logit_backward.py                            | test_logit_backward_eps                                                 |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                        | test_mT                                                                 |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                        | test_mT_noncontiguous                                                   |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                        | test_mT_shares_storage                                                  |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                        | test_mT_autograd                                                        |      1 |       0 |       0 |        1 |
| tests/test_mT.py                                        | test_mT_rank1_raises                                                    |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                   | test_masked_softmax_backward                                            |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power                                                       |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_negative                                              |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                              | test_matrix_power_small_k                                               |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm                                                                 |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_broadcast_stride_zero                                           |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_out_vllm_tma_column_major_weight                                |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_self_transpose                                                  |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_out_self_transpose                                              |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_large_shapes                                             |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_transposed_inputs_and_k_tails                            |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_large_shape_entrypoints                                  |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_empty                                             |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_out_resize                                        |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_capped_routes                                     |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_narrow_real_core_dim                              |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_panel_loops                                       |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_broadcast_materialize                             |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_specialized_launch_cap                            |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_review_out_validation                                    |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_dense_nt_out                                                    |      1 |       0 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_ascend_nt_over_launch_cap                                       |      1 |       0 |       0 |        1 |
| tests/test_mse_loss.py                                  | test_mse_loss                                                           |      1 |       0 |       0 |        1 |
| tests/test_mvlgamma_.py                                 | test_special_multigammaln                                               |      1 |       0 |       0 |        1 |
| tests/test_mvlgamma_.py                                 | test_mvlgamma_                                                          |      1 |       0 |       0 |        1 |
| tests/test_native_batch_norm_backward_masks.py          | test_batch_norm_backward_stats_and_output_mask                          |      1 |       0 |       0 |        1 |
| tests/test_neg.py                                       | test_neg                                                                |      1 |       0 |       0 |        1 |
| tests/test_neg.py                                       | test_neg_                                                               |      1 |       0 |       0 |        1 |
| tests/test_neg.py                                       | test_neg_bf16_small_tensor                                              |      1 |       0 |       0 |        1 |
| tests/test_neg.py                                       | test_neg__bf16_small_tensor                                             |      1 |       0 |       0 |        1 |
| tests/test_neg.py                                       | test_neg_bf16_preserves_signed_zero                                     |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py      | test_nested_tensor_from_mask_left_aligned                               |      1 |       0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py      | test_nested_tensor_from_mask_left_aligned_edge                          |      1 |       0 |       0 |        1 |
| tests/test_new_ones.py                                  | test_new_ones                                                           |      1 |       0 |       0 |        1 |
| tests/test_new_ones.py                                  | test_new_ones_different_size                                            |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_                                                            |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_float_                                                |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_float_tensor                                                |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_float                                                |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_honors_generator                                            |      1 |       0 |       0 |        1 |
| tests/test_normal.py                                    | test_normal_tensor_tensor                                               |      1 |       0 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm                                                       |      1 |       0 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm_batch                                                 |      1 |       0 |       0 |        1 |
| tests/test_nuclear_norm.py                              | test_nuclear_norm_non_contiguous                                        |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_dispatch_and_compute                                               |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_saved_hooks_and_fresh_data                                         |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_batched_ormqr_all_parameter_gradients                              |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_householder_vjp_is_independent_of_tf32                             |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_ormqr_rejects_unsupported_dtype                                    |      1 |       0 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_backward_private_buffer_does_not_mutate_caller                     |      1 |       0 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_accuracy                                         |      1 |       0 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_broadcast                                        |      1 |       0 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_ndim3plus                                        |      1 |       0 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_broadcast_ndim3plus                              |      1 |       0 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_dispatch_and_compute                                               |      1 |       0 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_saved_hooks_and_fresh_data                                         |      1 |       0 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_pixel_unshuffle_factor_layout_keyword_and_vjp                      |      1 |       0 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_pixel_unshuffle_out_keeps_validation                               |      1 |       0 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_pixel_unshuffle_input_mutation                                     |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_dispatch_and_compute                                               |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_leaf_not_modified                                                  |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_saved_hooks_and_fresh_data                                         |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_negative_order_autograd_error_and_no_mutation                      |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_successful_inplace_version_and_nonleaf_view                        |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_chained_view_of_leaf_rejected_before_write                         |      1 |       0 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_registered_no_grad_version                                         |      1 |       0 |       0 |        1 |
| tests/test_rand_like.py                                 | test_rand_like                                                          |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py                 | test_reflection_pad3d_backward                                          |      1 |       0 |       0 |        1 |
| tests/test_replication_pad1d.py                         | test_replication_pad1d                                                  |      1 |       0 |       0 |        1 |
| tests/test_replication_pad1d.py                         | test_replication_pad1d_out                                              |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__coo_grow                                         |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__coo_identity                                     |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__coo_empty_to_dense_dims                          |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__coo_empty_change_dims                            |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__coo_nonempty_dense_template_raises               |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__coo_shrink_raises                                |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__unsupported_layouts                              |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__storage_alias                                    |      1 |       0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                         | test_resize_as_sparse__hybrid                                           |      1 |       0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell                                             |      1 |       0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell_non_contiguous                              |      1 |       0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell_zero_sized                                  |      1 |       0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell_invalid_input                               |      1 |       0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell_autograd_graph                              |      1 |       0 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell_keyword_arguments                           |      1 |       0 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu                                                              |      1 |       0 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu_                                                             |      1 |       0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_runtime_tuple_keys_preserve_nested_abi_without_values              |      1 |       0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive                 |      1 |       0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_include_dtype_and_alignment                      |      1 |       0 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_pointwise_schema_preserves_explicit_constexpr_arguments            |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_vjp                                                                |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_registered_forward_backward                                        |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_index_autograd                                                     |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_prepared_fresh_gradients                                           |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_prepared_saved_tensor_hook_layout                                  |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_scatter_add_saves_index_only                                       |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_scalar_scatter_vjp                                                 |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_scalar_scatter_native_unsupported_gradient_shape                   |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_scalar_scatter_invalid_dim                                         |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_scatter_add_supplied_gradient                                      |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_prepared_plan_rechecks_index_stride                                |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_frozen_larger_source                                               |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_backward_invalid_column                                            |      1 |       0 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_registered_scatter_add_gradient                                    |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy                                               |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_noncontiguous_input                           |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_strided_input                                 |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_broadcast_input                               |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_storage_offset                                |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_independent_storage                           |      1 |       0 |       0 |        1 |
| tests/test_select_copy.py                               | test_accuracy_select_copy_error_paths                                   |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_vjp                                                                |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_always_zero                                                   |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_registered_forward_backward                                        |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_pointwise_autograd                                                 |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_fresh_gradients                                           |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_saved_tensor_hook_layout                                  |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_gradient_is_independent_and_writable                          |      1 |       0 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_backward_does_not_retain_input_values                         |      1 |       0 |       0 |        1 |
| tests/test_skip_layer_norm.py                           | test_skip_layernorm                                                     |      1 |       0 |       0 |        1 |
| tests/test_slow_conv_transpose2d_backward.py            | test_slow_conv_transpose2d_backward                                     |      1 |       0 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_cuda_runtime_owns_visibility_and_tensor_operations                 |      0 |       1 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_hip_runtime_uses_rocm_visibility_names_without_changing_torch_api  |      0 |       1 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_maca_runtime_uses_metax_visibility_without_changing_torch_api      |      0 |       1 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_musa_runtime_uses_mthreads_visibility_and_torch_api                |      0 |       1 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_runtime_rejects_missing_or_empty_device_api                        |      0 |       1 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_runtime_metadata_keeps_architecture_separate_from_platform         |      0 |       1 |       0 |        1 |
| tests/flagtune/test_device_runtime.py                   | test_runtime_resolves_benchmark_only_through_triton_boundary            |      0 |       1 |       0 |        1 |
| tests/flagtune/test_published_regression.py             | test_published_regression                                               |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_dense_transpose_detection_matches_torch                            |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_fp16_router_gemm_uses_ppu                                          |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_fp16_nt_router_gemm_without_aiu                                    |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_mm_reuses_column_major_gemv                                        |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_addmm_column_major_gemv_split_k                                    |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                           | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                 | test_act_quant_triton                                                   |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_backward_fused_kernel_count                                |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                   | test_addcdiv_backward_fp64_denominator                                  |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_fp8_full_reduction                                            |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                      | test_amin__fp8_full_reduction                                           |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                      | test_amin_backward_single_kernel                                        |      0 |       1 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange_start_const_runs_bitwise                                    |      0 |       1 |       0 |        1 |
| tests/test_arange_start.py                              | test_arange_start_index_path_bitwise                                    |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_all_nan_full_vocab                                          |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_all_nan_mid_vocab                                           |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_partial_nan_is_in_range                                     |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_small_n_all_nan_is_in_range                                 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_metax_wide_last_dim                                         |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                    | test_argmax_metax_wide_fallback                                         |      0 |       1 |       0 |        1 |
| tests/test_beam_search_score.py                         | test_beam_search_score                                                  |      0 |       1 |       0 |        1 |
| tests/test_beam_search_score.py                         | test_beam_search_score_                                                 |      0 |       1 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                         | test_bitwise_or_scalar_                                                 |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double                                                        |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_strided                                                |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_special_values                                         |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_integer_limits                                         |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_autograd                                               |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_complex                                                |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_negative_view                                          |      0 |       1 |       0 |        1 |
| tests/test_cast_Double.py                               | test_cast_Double_sparse                                                 |      0 |       1 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                  | test_backward_cached_launch_stream_and_fresh_values                     |      0 |       1 |       0 |        1 |
| tests/test_clamp_nan.py                                 | test_hygon_clamp_contiguous_tensor_nan                                  |      0 |       1 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                 | test_conv_depthwise3d_backward_fp64                                     |      0 |       1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                 | test_cudnn_batch_norm_backward                                          |      0 |       1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                 | test_cudnn_batch_norm_backward_fp64_split                               |      0 |       1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_flash_attention_backward_native_dropout                            |      0 |       1 |       0 |        1 |
| tests/test_flash_attention_backward.py                  | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq     |      0 |       1 |       0 |        1 |
| tests/test_hygon_addmm_precision.py                     | test_hygon_addmm_issue_precision                                        |      0 |       1 |       0 |        1 |
| tests/test_hygon_addmm_precision.py                     | test_hygon_addmm_long_vector_layouts                                    |      0 |       1 |       0 |        1 |
| tests/test_hygon_addmm_precision.py                     | test_hygon_addmm_long_vector_cancellation                               |      0 |       1 |       0 |        1 |
| tests/test_hygon_addmm_precision.py                     | test_hygon_addmm_zero_alpha_ignores_nonfinite_inputs                    |      0 |       1 |       0 |        1 |
| tests/test_hygon_addmm_precision.py                     | test_hygon_addmm_long_vector_out_alias                                  |      0 |       1 |       0 |        1 |
| tests/test_hygon_addmm_precision.py                     | test_hygon_addmm_long_vector_zero_strides                               |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_int32_wide_bound                                         |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_inplace_rejects_expanded_destination                     |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_bf16_repeated_exact_sum                                  |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_bf16_high_precision_reference                            |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_alias_byte_ranges                                        |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_empty_validates_alpha                                    |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_layout_contract                                          |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_empty_contract                                           |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_rejects_invalid_metadata                                 |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_scalar_contract                                          |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_alias_contract                                           |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_lazy_negative_values                                     |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_lazy_negative_index                                      |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_inplace_alias_views                                      |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_revalidates_mutated_index                                |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_rejects_device_mismatch                                  |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_large_source_address                                     |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_bf16_preserves_fp32_alpha                                |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_fp16_rejects_finite_alpha_overflow                       |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty              |      0 |       1 |       0 |        1 |
| tests/test_index_add.py                                 | test_index_add_singleton_noncanonical_stride                            |      0 |       1 |       0 |        1 |
| tests/test_less_.py                                     | test_less__fp8_rejected                                                 |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum                                                     |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_dtype_and_public_api                                |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_integer_input_with_float_dtype                      |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_complex                                             |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_empty                                               |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_noncontiguous                                       |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_scalar                                              |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_special_values                                      |      0 |       1 |       0 |        1 |
| tests/test_linalg__powsum.py                            | test_linalg__powsum_invalid_dim                                         |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_2d                                                                 |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_2d_keepdim                                                         |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_batch                                                              |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_batch_nondefault_dim                                               |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_dtype_param                                                        |      0 |       1 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                        | test_large                                                              |      0 |       1 |       0 |        1 |
| tests/test_metax_index_put_large_stride.py              | test_index_put_large_paged_stride_and_graph                             |      0 |       1 |       0 |        1 |
| tests/test_metax_index_put_large_stride.py              | test_index_put_transposed_and_accumulate                                |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_kernel_general_host_tma_vllm_column_major_weight_compile_error  |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_evas_small_batch_mm_graph_replay                                   |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_backward                                                        |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_backward_entry                                                  |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_backward_autograd                                               |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_backward_selectable_path                                        |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_backward_cached_geometry_uses_current_strides                   |      0 |       1 |       0 |        1 |
| tests/test_mm.py                                        | test_mm_backward_launches_flag_gems_kernels                             |      0 |       1 |       0 |        1 |
| tests/test_nll_loss_nd.py                               | test_nll_loss_nd_forward                                                |      0 |       1 |       0 |        1 |
| tests/test_nll_loss_nd.py                               | test_nll_loss_nd_backward                                               |      0 |       1 |       0 |        1 |
| tests/test_ormqr_backward.py                            | test_nondefault_stream                                                  |      0 |       1 |       0 |        1 |
| tests/test_pairwise_distance.py                         | test_pairwise_distance_fp64                                             |      0 |       1 |       0 |        1 |
| tests/test_pixel_unshuffle_backward.py                  | test_nondefault_stream                                                  |      0 |       1 |       0 |        1 |
| tests/test_polygamma_backward_.py                       | test_nondefault_stream                                                  |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_gate_engages                                         |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_gate_defers                                          |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_gate_limits_follow_element_width                     |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax                                                      |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_out                                                  |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_half_to_float                                        |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_neg_inf                                              |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_at_row_cap                                           |      0 |       1 |       0 |        1 |
| tests/test_rdna4_softmax.py                             | test_rdna4_softmax_non_contiguous                                       |      0 |       1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                             | test_accuracy_rnn_relu_cell_complex_rejected                            |      0 |       1 |       0 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py        | test_scaled_dot_product_cudnn_attention                                 |      0 |       1 |       0 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py        | test_scaled_dot_product_cudnn_attention_with_attn_bias                  |      0 |       1 |       0 |        1 |
| tests/test_scaled_dot_product_cudnn_attention.py        | test_scaled_dot_product_cudnn_attention_logsumexp                       |      0 |       1 |       0 |        1 |
| tests/test_scatter_add_backward.py                      | test_prepared_current_stream_and_hooks                                  |      0 |       1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_backward_input_device_guard                                        |      0 |       1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_current_stream_and_hooks                                  |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                       | test_accuracy_adaptive_max_pool3d_empty_output                          |      0 |       0 |       1 |        1 |
| TOTAL                                                   |                                                                         |    480 |     121 |       1 |      602 |
|                    filepath                     |                          function                           | passed | skipped | SUBTOTAL |
| ----------------------------------------------- | ----------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_softshrink.py                        | test_softshrink                                             |      1 |       0 |        1 |
| tests/test_softshrink.py                        | test_softshrink_out                                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe_requires_layout        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe_skips_index_validation |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py              | test_sparse_sampled_addmm                                   |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py              | test_sparse_sampled_addmm_large                             |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py              | test_sparse_sampled_addmm_out                               |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_guard_scalar            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_guard_tensor            |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py     | test_special_hermite_polynomial_he                          |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py     | test_special_hermite_polynomial_he_scalar_x                 |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py     | test_special_hermite_polynomial_he_scalar_scalar            |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                  | test_special_log_ndtr                                       |      1 |       0 |        1 |
| tests/test_special_ndtri.py                     | test_special_ndtri                                          |      1 |       0 |        1 |
| tests/test_special_ndtri.py                     | test_special_ndtri_edge_values                              |      1 |       0 |        1 |
| tests/test_special_ndtri.py                     | test_special_ndtri_non_contiguous                           |      1 |       0 |        1 |
| tests/test_special_ndtri.py                     | test_special_ndtri_unsupported_dtype                        |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward_dispatch.py | test_special_xlog1py_torch_dispatch_and_cpu_isolation       |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze_                                               |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__int_dtypes                                    |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__non_contiguous                                |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__expanded_stride_zero                          |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__storage_offset                                |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__rejects_out_of_range_dim                      |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__rejects_out_of_range_dims                     |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__rejects_duplicate_dims                        |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__rejects_inplace_on_grad_leaf                  |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__backward                                      |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__dim                                           |      1 |       0 |        1 |
| tests/test_squeeze_.py                          | test_squeeze__dims                                          |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_unsupported_shell_input_dtype                     |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_finite_extremes                                   |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_nonfinite_window_support                          |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_empty_batch_or_signal_follows_native              |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_invalid_inputs                                    |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_center_rejects_explicit_align                     |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_empty_batch_gradients                             |      1 |       0 |        1 |
| tests/test_stft.py                              | test_stft_center_empty_batch_gradients                      |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims_                                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__negative_dims                                |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__non_contiguous                               |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__scalar_and_empty                             |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__aliasing                                     |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__version_counter                              |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__version_counter_identity                     |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__invalid_dims                                 |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__expanded_overlap                             |      1 |       0 |        1 |
| tests/test_swapdims_.py                         | test_swapdims__int_dtypes                                   |      1 |       0 |        1 |
| tests/test_tanh.py                              | test_tanh                                                   |      1 |       0 |        1 |
| tests/test_tanh.py                              | test_tanh_                                                  |      1 |       0 |        1 |
| tests/test_tanh.py                              | test_tanh_backward                                          |      1 |       0 |        1 |
| tests/test_tanh.py                              | test_tanh_backward_non_contiguous                           |      1 |       0 |        1 |
| tests/test_tanh.py                              | test_tanh_backward_standalone_op                            |      1 |       0 |        1 |
| tests/test_threshold_.py                        | test_threshold_                                             |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_complex                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy                                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_scalar                         |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_non_contiguous                 |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_same_dim_does_not_alias        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_transpose_copy_invalid_dims                            |      1 |       0 |        1 |
| tests/test_transpose_copy.py                    | test_accuracy_transpose_copy_float8                         |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward                                          |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_noncontiguous                            |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_empty                                    |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_rejects_low_rank                         |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_plan_uses_queried_sm_count               |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_registered_dispatch                      |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_keeps_cpu_autograd                       |      1 |       0 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_grid_decomposition                       |      1 |       0 |        1 |
| tests/test_unfold_copy.py                       | test_unfold_copy                                            |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index                                           |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_with_none_and_tensor                      |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_bad_index_dtype                     |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_non_broadcastable_indices           |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_empty_indices                       |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_error_too_many_indices                    |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_non_contiguous_input                      |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_non_contiguous_input_with_none            |      1 |       0 |        1 |
| tests/test_unsafe_index.py                      | test_unsafe_index_zero_dim_index_negative                   |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                | test_upsample_bicubic2d                                     |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d_boundaries                           |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d_backward                             |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d_backward_bfloat16_cancellation       |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py     | test_upsample_trilinear3d_backward                          |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward                                          |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_stride2                                  |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_noncontiguous                            |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_odd_sizes                                |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_empty                                    |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_rejects_shape_mismatch                   |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_rejects_non_scalar_grad                  |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_forward_backward_reaches_gems                     |      1 |       0 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_keeps_cpu_autograd                       |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_self                                             |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_self_scalar                                      |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_self_scalar_other                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_self_out                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_self_out_cross_device                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_uniform_condition_strided_storage                |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_uniform_condition_boundaries                     |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_uniform_condition_scalar                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_uniform_condition_overlapping_output_rejected    |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_uniform_condition_graph_reloads_inputs           |      1 |       0 |        1 |
| tests/test_where_self_out.py                    | test_where_invalid_broadcast_raises_runtime_error           |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_unsafe.py   | test_sparse_compressed_tensor_unsafe_dtype                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u                         |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_small_int               |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_rejects_fp8             |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_u.py    | test_special_chebyshev_polynomial_u_tensor_n                |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_window_promotes_low_precision_input               |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_ascend_complex_half_promotion                     |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft                                                   |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_center                                            |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_torch_dispatch                                    |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_real_output_and_complex_window_promotion          |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_gradients                                         |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_padding_and_promotion_gradients                   |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_empty_signal_gradients                            |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_lazy_views                                        |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_chunked_forward_and_backward                      |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_nonfinite                                         |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_default_align_odd_window_native_boundary          |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_fused_complex_window_gradients                    |      0 |       1 |        1 |
| tests/test_stft.py                              | test_stft_center_fused_complex_window_gradients             |      0 |       1 |        1 |
| tests/test_triu_backward.py                     | test_triu_backward_wired_into_autograd                      |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py                 | test_upsample_linear1d                                      |      0 |       1 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_backward_complex                                  |      0 |       1 |        1 |
| tests/test_vdot_backward.py                     | test_vdot_forward_backward_complex_reaches_gems             |      0 |       1 |        1 |
| TOTAL                                           |                                                             |    105 |      24 |      129 |
