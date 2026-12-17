|                                filepath                                |                                function                                | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py                                  | test_bool_out_input_generation_and_case_identity                       |      1 |      0 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                                  | test_reference_only_uses_bool_out                                      |      1 |      0 |       0 |        1 |
| tests/test_Concat.py                                                   | test_Concat                                                            |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory                                                       |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                              | test__pin_memory_registered_on_cpu_key                                 |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                                             | test_underscore_weight_norm                                            |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                                      | test_accuracy_adaptive_avg_pool1d_forward                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                             | test_adaptive_max_pool3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                                 | test_addcdiv_                                                          |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_real_dtypes                                               |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_0d                                                        |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_1d_matches_native_error                                   |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_mutation_through_view                                     |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_matches_native_view_table                                 |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_diagnostics_parity                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_accuracy_aminmax_no_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax                                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_zero                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_inf                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test__aminmax_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_nan                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_resizes_and_aliases                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_out_rejects_mismatch                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_underscore_aminmax_empty_matches_aten                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_coordinate_view                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_no_dim_strided                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_zero_ties_in_tail                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_selective_gradient                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_noncontiguous_and_nan                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                                   | test_argmin                                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                           | test_atan2_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                           | test_atan2_backward_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                           | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                           | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                           | test_atan2_backward_bf16_broadcast_rounding                            |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                               | test_avg_pool2d                                                        |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                               | test_avg_pool2d_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                         | test_batch_norm_stats                                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                            | test_binary_cross_entropy_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                            | test_binary_cross_entropy_backward_weighted                            |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                              | test_bitwise_not                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                              | test_bitwise_not_                                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_extremes                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor_                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                       | test_bitwise_xor_tensor__extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_fractional                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_requires_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_integer_limits                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_negative_view                                           |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                                    | test_cdist                                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                                    | test_cdist_batched_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_channel_shuffle_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_keeps_first_order_contract                               |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip                                                     |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_                                                    |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_low_precision                                       |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__low_precision                                      |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_value_ranges                                        |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__value_ranges                                       |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_value_ranges_byte                                   |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_scalar_conversion                                   |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_dtype_extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_nan_propagation                                     |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations                                                      |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_int_bool                                             |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_row_order                                            |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_nan_inf                                              |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_default_arguments                                    |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_rejects_negative_r                                   |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_rejects_non_1d                                       |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                               | test_accuracy_contiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d_bias                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d_groups                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_2d                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_2d_dilation                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_1d                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_3d                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_invalid_padding                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_same_strided_raises                              |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_noncontiguous_input                                 |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim                                              |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_with_nan                                     |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_bool                                         |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim                                              |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_with_nan                                     |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_bool                                         |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_dim0                                                |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad                                                           |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_                                                          |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_byte                                                  |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad__value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_params                                                    |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_params                                                |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_byte                                                      |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy                                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_int                                                 |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_low_precision                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_single_element                                      |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_value_ranges                                        |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_params                                              |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_broadcast                                           |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_coo                                                 |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_matches_indices_formula                             |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_unsupported_layouts_raise                           |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_dispatch_stability                                  |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout_                                                          |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout__noop                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding                                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_permuted                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_default_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward_extreme       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_                                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__byte                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__range                                                        |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__integer_identity                                             |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__infinite_values                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__empty_and_zero_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax                                                              |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_with_nan                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_nan_injection_grid                                           |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_range                                                    |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_empty_and_zero_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d                                             |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py                  | test_functional_sym_constrain_range_for_size                           |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                          | test_accuracy_fused_moving_avg_obs_fake_quant                          |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward_other                                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward_view                                                 |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__scalar_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward_rejects_leaf                                         |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__scalar_backward_rejects_leaf                                  |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__aliased_operand                                               |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__view_receiver                                                 |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__invalid_operand                                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_accuracy_grid_sampler_2d_backward_grad_input_only                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_accuracy_grid_sampler_2d_backward_grad_grid_only                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward_out_of_range_grid                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward_bicubic_raises                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward_reflection_boundaries                    |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar_                                                        |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_range                                            |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_range                                              |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_scalar_params                                    |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_scalar_params                                      |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__same_value_extremes                                    |      1 |      0 |       0 |        1 |
| tests/test_hardswish_backward.py                                       | test_hardswish_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_hinge_embedding_loss.py                                     | test_hinge_embedding_loss                                              |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                               | test_huber_loss                                                        |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                               | test_huber_loss_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_igamma_backward.py                                          | test_igamma_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py                  | test_infinitely_differentiable_gelu_backward                           |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                              | test_is_all_true                                                       |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                              | test_accuracy_is_all_true_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                                 | test_isneginf                                                          |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                                 | test_isneginf_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss                                                           |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_int_reduction                                             |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_functional                                                |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_invalid_reduction                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_byte                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_float_range                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_int_range                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_same_value_extremes                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_float_range                                     |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_int_range                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_float_params                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_int_params                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky_upper                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_batched                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_partial_grads                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_fewer_reflectors              |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_noncontiguous                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_single_reflector              |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py                      | test_linalg_householder_product_backward_empty                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_matches_native                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_single_factor                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_forward_unchanged                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_common                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_large                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_out_parameter                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_linalg_matrix_power_out                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_out_missing_raises                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_invalid_shape_rejected                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve.py                                             | test_linalg_solve                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve.py                                             | test_linalg_solve_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                                 | test_linspace                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                              | test_log_normal_                                                       |      1 |      0 |       0 |        1 |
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
| tests/test_logit_backward.py                                           | test_logit_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                                           | test_logit_backward_eps                                                |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT                                                                |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_shares_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                       | test_mT_rank1_raises                                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                                  | test_masked_softmax_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d_default_stride                                         |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum                                                           |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_single_side                                      |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_nan                                              |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_signed_zero                                      |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_direct_entry                                     |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_zero_numel                                       |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_mm_w8a8_int8_strides                                              |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_scaled_empty_bias                                                 |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_tensor_scales_without_bias                                        |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_prequantized                                                      |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_long_k_overflow                                                   |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_mixed_scales                                                      |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_graph_updates                                                     |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_invalid                                                           |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss                                                 |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_forward_backward_consistency                    |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_out_variants                                    |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_empty_batch                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_unbatched_none_is_scalar                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_noncontiguous_inputs                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_rejects_invalid_reduction                       |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_rejects_invalid_p                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_validates_shapes_and_dtypes                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_requires_vector_target_for_2d_input             |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_requires_vector_weight                          |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_out_of_bounds_target_in_subprocess              |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_backward_out_of_bounds_target_in_subprocess     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian                                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_large_flat                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_hygon_flat_above_block_limit                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim                                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_large_radix_path                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_all_nan_rows                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_large_int                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_non_contiguous_out                           |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_bool_unsupported                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_byte_boundaries                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out_byte_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_byte_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_byte_boundaries                              |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                      | test_neg                                                               |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                      | test_neg_                                                              |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                      | test_neg_bf16_small_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                      | test_neg__bf16_small_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_neg.py                                                      | test_neg_bf16_preserves_signed_zero                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                     | test_nested_tensor_from_mask_left_aligned                              |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                     | test_nested_tensor_from_mask_left_aligned_edge                         |      1 |      0 |       0 |        1 |
| tests/test_new_ones.py                                                 | test_new_ones                                                          |      1 |      0 |       0 |        1 |
| tests/test_new_ones.py                                                 | test_new_ones_different_size                                           |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_coo_plain                                                     |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_coo_hybrid                                                    |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_matches_values_formula                                        |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_single_entry                                                  |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_uncoalesced                                                   |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_zero_values_still_count                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_compressed_layouts                                            |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_compressed_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_compressed_zero_nnz                                           |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_dense_raises                                                  |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                                      | test_nnz_dispatch_stability                                            |      1 |      0 |       0 |        1 |
| tests/test_normal_functional.py                                        | test_normal_functional                                                 |      1 |      0 |       0 |        1 |
| tests/test_ones.py                                                     | test_ones                                                              |      1 |      0 |       0 |        1 |
| tests/test_ones.py                                                     | test_ones_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle.py                                            | test_pixel_shuffle                                                     |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_forward                                  |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_no_grad_with_grad_inputs                 |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_optional_affine                          |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_large_normalized_shape                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_noncontiguous_fallback                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_rejects_mismatched_metadata              |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_rejects_mismatched_device                |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_validates_normalized_shape               |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward_optional_affine                 |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward_large_normalized_shape          |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward_residual_only                   |      1 |      0 |       0 |        1 |
| tests/test_randn_like.py                                               | test_randn_like                                                        |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d                                                  |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_list_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_empty_padding                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_3d_input                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out                                              |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_3d_input                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_empty_padding                                |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                                      | test_remainder_nonfinite_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                                      | test_remainder_integer_controls                                        |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                                      | test_remainder_empty_contract                                          |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy                                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_noncontiguous_input                         |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_broadcast_input                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_storage_offset                              |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_independent_storage                         |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_zero_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_size_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round                                                             |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_                                                            |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_decimals                                                    |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_half_to_even                                                |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_backward_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                                   | test_rshift_tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                                   | test_rshift_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                                   | test_rshift_output_overloads                                           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_flash_attention                                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_flash_attention_ascend_dispatch                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_legacy                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_legacy_backward                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_square_qk_even_mn                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_nonsquare_qk                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_ascend_d256_gradients                |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_ascend_d256_cached_gradients         |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_import_enumerates_all_cases_without_device_calls                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_ascend_known_fnuz_conversion_is_unsupported                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_unrelated_compiler_errors_are_not_skipped                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_metax_known_native_rowwise_rejection                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_other_native_errors_are_not_skipped                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_resource_and_unknown_errors_propagate                             |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_unselected_tests_do_not_probe                                     |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy                                              |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_noncontiguous_input                          |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_strided_input                                |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_broadcast_input                              |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_storage_offset                               |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_independent_storage                          |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_error_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_sign_always_zero                                                  |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_pointwise_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_sign_gradient_is_independent_and_writable                         |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_sign_backward_does_not_retain_input_values                        |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_index_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_slice_supplied_gradient                                           |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_fused_forward_layout_and_slice_defaults                           |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_empty_forward                                                     |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_metadata_only_backward_saves_no_tensors                           |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_output_inplace_mutation_then_backward                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d_backward.py                           | test_slow_conv_transpose3d_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm                                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_rejects_shape_mismatch                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_dense_mat1_fallback                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_dense_mat1_uses_gems_addmm                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_out_resize                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_dispatch_reaches_gems_impl                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_out_dense_mat1                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_out_overload_dispatch_reaches_gems_impl                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                        | test_sparse_csc_tensor_explicit_size                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                        | test_sparse_csc_tensor_infer_size                                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                        | test_sparse_csc_tensor_infer_size_trailing_empty_rows                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                        | test_sparse_csc_tensor_aliases_values                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                        | test_sparse_csc_tensor_rejects_dtype_mismatch                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                                        | test_sparse_csc_tensor_roundtrip_to_csr                                |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                        | test_backend_overrides_existing_export                                 |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                        | test_backend_adds_declared_name                                        |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                        | test_backend_internal_function_is_not_exported                         |      1 |      0 |       0 |        1 |
| tests/test_spec_op_registrar.py                                        | test_declared_exports_ignores_wildcard                                 |      1 |      0 |       0 |        1 |
| tests/test_special_digamma.py                                          | test_special_digamma_large                                             |      1 |      0 |       0 |        1 |
| tests/test_special_digamma.py                                          | test_special_digamma_small_positive                                    |      1 |      0 |       0 |        1 |
| tests/test_special_digamma.py                                          | test_special_digamma_negative                                          |      1 |      0 |       0 |        1 |
| tests/test_special_digamma.py                                          | test_special_digamma_mid                                               |      1 |      0 |       0 |        1 |
| tests/test_special_i0e.py                                              | test_special_i0e                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_i0e.py                                              | test_special_i0e_out                                                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_predictor_dependency_failure_is_shared_across_models              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_predictor_preflight_initializes_once_under_concurrency            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_missing_fused_model_keeps_unfused_model_enabled                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_failure_isolates_platform_dtype_and_recovery                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_identity_discovery_failure_recovers_without_stale_state           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_direct_tuner_retry_bypasses_best_config_cache                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_dispatch_switches_only_for_current_model                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_preserves_base_and_overlays_children    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_duplicate_children              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_unexpected_new_identity         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_unexpected_final_identity       |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_complex_dtypes                                            |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_conjugate_bit_input                                       |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_dispatch_stability                                        |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_single_kernel                                    |      0 |      0 |       1 |        1 |
| tests/test_cast_Char.py                                                | test_cast_Char_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_cached_launch_stream_and_fresh_values                    |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_fp8                                                 |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm                                           |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_with_alpha                                |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_transpose                                 |      0 |      0 |       1 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding.py                                                | test_embedding_dense_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_ge_.py                                                      | test_ge__unsupported_dtype                                             |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_dtype_and_endpoints                      |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_cpu_allocation_options                   |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_default_and_meta_device                  |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                   |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_existing_step_rejection                  |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output          |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_endpoints                           |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation            |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_allocation_options                  |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                                 | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected              |      0 |      0 |       1 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_device_guard                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_mm_w8a8_int8                                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_mm_w8a8_int8_updates                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_mm_w8a8_int8_empty                                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_mm_w8a8_int8_reject_float                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_scaled_bias                                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_scaled_graph_bias_updates                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_scaled_validation                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                             | test_scaled_unaligned_weight                                           |      0 |      0 |       1 |        1 |
| tests/test_multi_margin_loss.py                                        | test_multi_margin_loss_hygon_reduced_routes                            |      0 |      0 |       1 |        1 |
| tests/test_pad_packed_sequence.py                                      | test_pad_packed_sequence                                               |      0 |      0 |       1 |        1 |
| tests/test_pad_packed_sequence.py                                      | test_pad_packed_sequence_padding                                       |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8_weight_updates                                 |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8_encodings                                      |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8_mthreads_shapes                                |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_fp8                                                         |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round__fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_out_fp8                                                     |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_decimals_half_scaled_tie                                    |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_backward_single_kernel                                      |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_decimals_aten_overload                                      |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm                                                         |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_out                                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_empty                                                   |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_schema                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_fast_route                                              |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_descriptor_dtype_switch                                 |      0 |      0 |       1 |        1 |
| tests/test_sign_backward.py                                            | test_backward_input_device_guard                                       |      0 |      0 |       1 |        1 |
| tests/test_sign_backward.py                                            | test_prepared_current_stream_and_hooks                                 |      0 |      0 |       1 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_current_stream_and_hooks                                 |      0 |      0 |       1 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_same_device_backend_requirement                                   |      0 |      0 |       1 |        1 |
| tests/test_index_copy.py                                               | test_index_copy_backward                                               |      0 |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_low_precision                                               |      0 |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round__low_precision                                              |      0 |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_out_low_precision                                           |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                        |    454 |      4 |      68 |      526 |
|                       filepath                       |                          function                          | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ---------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_logit.py                          | test_special_logit                                         |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out                                     |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_eps_none                                |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_extreme_values                          |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_nan_input                               |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_inf_input                               |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_of_range                            |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_eps_none                            |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_out_of_range                        |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_extreme_values                      |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_nan_input                           |      1 |       0 |        1 |
| tests/test_special_logit.py                          | test_special_logit_out_inf_input                           |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t                |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t_scalar_n       |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy                                 |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_different_dims                  |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_edge_cases                      |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma                                        |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_statistics                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_randomness                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_tiny_alpha                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_reproducible                 |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_non_floating                   |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_advances_state               |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes_                                             |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__negative_dims                               |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__non_contiguous                              |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__scalar_and_empty                            |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__aliasing                                    |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__version_counter                             |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__version_counter_identity                    |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__invalid_dims                                |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__expanded_overlap                            |      1 |       0 |        1 |
| tests/test_swapaxes_.py                              | test_swapaxes__int_dtypes                                  |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh                                                  |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_                                                 |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_backward                                         |      1 |       0 |        1 |
| tests/test_threshold_.py                             | test_threshold_                                            |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_complex                       |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy                               |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_scalar                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_non_contiguous                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_same_dim_does_not_alias       |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_transpose_copy_invalid_dims                           |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_float8                        |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward                                        |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_end_to_end                             |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_end_to_end_backward_node               |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_expanded_grad                          |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_noncontiguous                          |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_empty                                  |      1 |       0 |        1 |
| tests/test_uniform_.py                               | test_uniform_                                              |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py     | test_unsafe_masked_index_put_accumulate                    |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward                        |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_dtypes                 |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_precomputed_path       |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_out                    |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_noncontiguous_grad     |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                   | test_upsample_trilinear3d                                  |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros                                                 |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_inplace_boundaries_exact                         |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_overwrites_special_values_exact                  |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_noncontiguous_storage_exact                      |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_repeated_calls_exact                             |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros_factory_poisoned_allocation_exact               |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_launch_core_dim_limit                            |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_real_large_input_exact                           |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_capped_grid_covers_all_tiles_exact               |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros_factory_capped_grid_exact                       |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_float64                        |      0 |       1 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_kernel_ran                             |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy                         |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_dtype_mapping           |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_values                  |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_noncontiguous_batch     |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_transposed              |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_high_rank_noncontiguous |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_expanded                |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_storage_offset          |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_independent_storage     |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_empty                   |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_error_paths             |      0 |       1 |        1 |
| tests/test_zeros.py                                  | test_zero_launch_grid_capped_at_program_limit              |      0 |       1 |        1 |
| tests/test_zeros.py                                  | test_zero_capped_grid_covers_all_tiles                     |      0 |       1 |        1 |
| TOTAL                                                |                                                            |     69 |      15 |       84 |
