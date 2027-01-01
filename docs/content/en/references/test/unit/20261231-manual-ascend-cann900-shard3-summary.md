|                                filepath                                |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py                                  | test_bool_out_input_generation_and_case_identity                        |      1 |      0 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                                  | test_reference_only_uses_bool_out                                       |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_transposed_and_expanded                        |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_levels                                         |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_mutation_through_view                          |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_inference_tensor                               |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_scalar_and_empty                               |      1 |      0 |       0 |        1 |
| tests/test__fw_primal.py                                               | test_accuracy__fw_primal_dtype_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos                                                               |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_list_output_size                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                      | test_adaptive_max_pool1d_edge_cases                                     |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                             | test_add_rms_norm                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv                                                              |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_broadcast_bias                                      |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_single_input                                        |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_empty_dimensions                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all                                                                |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim                                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dims                                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_non_contiguous_view                                            |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_reduction_limits                                               |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_scalar_and_tail_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_grid_stride_accuracy                                           |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_stage_one_every_tile_accuracy                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_stage_two_multitile_accuracy                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_real_core_dim_and_ub_limits                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_noncontiguous_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_empty_identity_without_launch                                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_floating_truth_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim_and_dims_exact_accuracy                                    |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim_nested_loops_accuracy                                      |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_dim_tail_masks_review                                          |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_operator_contract_all_transposed                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_operator_contract_all_empty_axes                                   |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_operator_contract_all_uint8_global                                 |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_operator_contract_all_empty_axes_no_reduce_launch                  |      1 |      0 |       0 |        1 |
| tests/test_all.py                                                      | test_all_global_layout_includes_only_logical_values                     |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_dtype_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_archsinh.py                                                 | test_arcsinh_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                                            | test_w4a8_g128_packer_rejects_invalid_contracts                         |      1 |      0 |       0 |        1 |
| tests/test_atan2_.py                                                   | test_atan2_                                                             |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                               | test_avg_pool1d                                                         |      1 |      0 |       0 |        1 |
| tests/test_avg_pool1d.py                                               | test_avg_pool1d_default_stride                                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py                      | test_batch_norm_gather_stats_with_counts                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_bernoulli_tensor_real_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_bernoulli_backward_                                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_bernoulli_backward__leaf_error_preserves_input                     |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_bernoulli_backward_strided_storage                                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_zero_backward_results_are_independent                              |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_zero_backward_accumulates_into_existing_leaf_grad                  |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_bernoulli_tensor_backward_                                         |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_registered_bernoulli__gradient                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                                | test_bitwise_and_scalar_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                      | test_bitwise_right_shift                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                      | test_bitwise_right_shift_                                               |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_channel_int8_bmm                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_channel_int8_bmm_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8_aligned                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8_einsum_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8_rejects_non_int8                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_channel_int8_bmm_output_arguments                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                                | test_cast_Long                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                                | test_cast_Long_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                                     | test_celu                                                               |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                                     | test_celu_                                                              |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward_strided_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward_unused_chunk                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward_empty_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward_more_chunks_than_elems                              |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_backward_accumulates                                         |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_forward_is_a_view                                            |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                           | test_chunk_through_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                                    | test_clone                                                              |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                                    | test_clone_non_contiguous_values                                        |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                                    | test_clone_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                                    | test_clone_autograd_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                                    | test_clone_capped_grid_unaligned_tail                                   |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                                    | test_clone_ascend_large_shapes                                          |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_rejects_real_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                               | test_accuracy_contiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                                        | test_conv_tbc_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                                | test_copysign_                                                          |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_matches_reference                                  |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_mask_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_fully_masked_rows_are_exact_zero                                   |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_noncontiguous_qkv_and_mask                                         |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_cross_attention_validation_contract                                |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                          | test_head_dimension_upper_bound                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                               | test_cudnn_convolution_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                               | test_cudnn_convolution_backward_shape_and_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum                                                             |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_ascend_cumsum_widened_block_carry                                  |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_ascend_cumsum_reuses_programs                                      |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_operator_contract_cumsum_column_grid                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_operator_contract_cumsum_out                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_operator_contract_cumsum_empty_scalar_and_chunks                   |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_out_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_ascend_explicit_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_ascend_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_ascend_scalar_invalid_dim                                   |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_keeps_declared_name_when_backend_is_available                      |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_uses_registered_privateuse1_name                                   |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_env_override_wins                                                  |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_falls_back_to_declared_name_without_privateuse1                    |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_torch_fl_ascend_binds_registered_runtime                           |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_native_ascend_uses_npu_before_torch_fl_registration                |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                                   | test_explicit_vendor_keeps_existing_runtime_selection                   |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                         | test_digamma_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                         | test_digamma_backward_functional                                        |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                         | test_digamma_backward_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                         | test_digamma_backward_negative_input                                    |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                         | test_digamma_backward_igamma_precision                                  |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                         | test_digamma_backward_use_gems_entry                                    |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide                                                             |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_low_precision_value_ranges                                  |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_sentinel_divisors                                           |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_scalar_params                                               |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                                   | test_divide_scalar_params_low_precision                                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_channelwise                                  |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_groupwise                                    |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_rounding_and_nibbles                         |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_invalid                                      |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                                    | test_dyn_quant_matmul_4bit_compile                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_.py                                        | test_embedding_renorm_                                                  |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_                                                                |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_scalar_                                                         |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq__range                                                          |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq__self_compare                                                   |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq__broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_scalar__range                                                   |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_scalar__wrapped_number                                          |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                      | test_eq_scalar__special_scalars                                         |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1                                                              |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_                                                             |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                                    | test_expm1_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py               | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty          |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                          | test_feature_dropout                                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                          | test_feature_dropout_no_train                                           |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                          | test_feature_dropout_p_zero                                             |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                          | test_feature_dropout_p_one                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                          | test_feature_dropout_inplace                                            |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func                                             |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func_noncontiguous_kv_cache                      |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                                   | test_flash_attn_varlen_func_swap_qg                                     |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin_backward_nan_tie_and_strided                                  |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin_backward_single_input_and_dispatch                            |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                                     | test_fmin_nan_forward                                                   |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                                | test_full_like                                                          |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                                | test_full_like_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                                | test_full_like_transposed_memory_format                                 |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                                | test_full_like_4d_memory_format                                         |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                                | test_full_like_bool_canonical_bytes                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_rng_bridge_build_failure                             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_python_reservation_matches_native                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_python_reservation_contract                          |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_layout                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_generator_replay_and_independence                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_generator_word_increment                             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_generator_counter_carry                              |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_generator_offset_overflow_leaves_state_unchanged     |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_default_generator_replay                             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_empty_default_rng                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_rejects_nonfloating_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_rejects_wrong_generator_device                       |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_concurrent_generator_reservations                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_aten_autograd_uses_gems                              |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_checkpoint_replays_default_rng                       |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_float                                       |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_duplicate                                   |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_int                                         |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_edge                                        |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_negative_dim                                |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar                                      |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar_paths                                |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal                                                      |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_byte                                          |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_                                                     |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte                                                |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_                                              |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__byte                                         |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_range                                         |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_range                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_scalar_params                                 |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_params                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__same_value_extremes                                 |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__float_range                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__int_range                                    |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_float_wrap                               |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                      | test_gru                                                                |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                      | test_gru_data                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid_                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid__non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid__special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_same_tensors                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_tensors_same_shape               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_view_of_same_storage                       |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_as_strided_views                           |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_dtypes                           |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_shapes_different_storages        |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_empty_tensors                              |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_chunk_views                                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dtype_sweep                                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dispatch_stability                         |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors                                       |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weighted                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_weighted                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_non_uniform_bins                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_multidim                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_density_weighted            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_higher_dim_input                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_outliers                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_boundary_edges                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_dims                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_weighted                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_resize                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_dtype_mismatch                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_non_contiguous                    |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                                   | test_hypot_                                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                                         | test_igammac_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__acc_false                                         |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__acc_true                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__unsafe_param                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__unsafe_duplicate_accumulate                       |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__error_all_none                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__mixed_none_indices                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__empty_selection_noop                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__negative_index_wraps                              |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__half_accumulate_duplicates                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test_index_put_cpu_scalar_mask_cast                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test_index_put_scalar_integer_row                                       |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test_ascend_index_put_invalid_update_preserves_destination              |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                                   | test_all_target_kernels_widen_program_id_before_multiply                |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                                   | test_adaptive_avg_pool3d_tile_kernel_masks_use_widened_out64            |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                                   | test_cosine_similarity_int64_offset_no_overflow                         |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                                   | test_roll_int64_offset_and_mask_no_overflow                             |      1 |      0 |       0 |        1 |
| tests/test_int64_indexing_kernels.py                                   | test_adaptive_avg_pool3d_int64_offset_and_unravel_no_overflow           |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                             | test_is_same_size                                                       |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                             | test_is_same_size_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                             | test_is_same_size_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                             | test_is_same_size_needs_no_device_work                                  |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                             | test_is_same_size_nested_scopes                                         |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                             | test_is_same_size_preserves_existing_handler                            |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                                   | test_isreal                                                             |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                                   | test_isreal_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                                   | test_isreal_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                                   | test_isreal_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                                   | test_isreal_conj_bit                                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                      | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                      | test_dispatch_and_compute                                               |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                      | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                      | test_nondefault_stream                                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                      | test_empty_normalized_dimension                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm_backward.py                                      | test_strided_layer_norm_gradients                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal__byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar__byte                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_single_element                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_uses_autograd_function                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_requires_grad_mode                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                              | test_linalg_cholesky_ex_backward_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                            | test_linalg_inv_ex                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                            | test_linalg_inv_ex_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                            | test_linalg_inv_ex_check_errors                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor_out                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor_zero_pivot                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_default_identity                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_well_separated_spectrum                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_rank_deficient                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_shapes                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_matches_adjoint                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_tolerance_combinations                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_per_batch_tolerance                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_broadcast_tolerance                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_false                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_true                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_order_33                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_shapes                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_general_large_shapes                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_general_dense_low_rank                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out_wrong_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out_wrong_device                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_fp64_rejected                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_negative_tolerances                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_extreme_scales                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_empty_validates_tolerances             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                           | test_linalg_svdvals                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                           | test_linalg_svdvals_batch                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_svdvals.py                                           | test_linalg_svdvals_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_log.py                                                      | test_log                                                                |      1 |      0 |       0 |        1 |
| tests/test_log.py                                                      | test_log_int_bool_promotes_to_float32                                   |      1 |      0 |       0 |        1 |
| tests/test_log.py                                                      | test_log_int_bool_0d_promotes_to_float32                                |      1 |      0 |       0 |        1 |
| tests/test_log.py                                                      | test_log_int_bool_empty_promotes_to_float32                             |      1 |      0 |       0 |        1 |
| tests/test_log.py                                                      | test_log_int_bool_noncontiguous_promotes_to_float32                     |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                                              | test_log_sigmoid                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                              | test_logical_and                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                              | test_logical_and_                                                       |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_matches_aten_composite                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_large_and_neg_inf                      |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp_backward_empty_reduction                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_no_grad_input                                   |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_accuracy_logsumexp                                                 |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                                | test_logsumexp_backward_high_rank_and_duplicate_dims                    |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                      | test_margin_ranking_loss                                                |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                      | test_margin_ranking_loss_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_self_only                                          |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                          | test_matmul_backward_other_only                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices                                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_with_indices_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_min_val_and_nan_indices                                 |      1 |      0 |       0 |        1 |
| tests/test_max_pool2d.py                                               | test_max_pool2d_padded_all_neg_inf                                      |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum                                                            |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_single_side                                       |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_ties                                              |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_nan                                               |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_signed_zero                                       |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_direct_entry                                      |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_zero_numel                                        |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_scalar_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_scalar_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_int                                              |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_int_float_scalar                                 |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_bool                                             |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_scalar_scalar_float                                            |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_tensor_                                                 |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_tensor_scalar_inplace_tuning                                   |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_broadcast_shape                                                |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_large_tensor_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_large_tensor_scalar_dtypes                                     |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_large_tensor_scalar_inplace                                    |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_grid_meta_review                                       |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_grid_stride_review                                     |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_noncontiguous_scalar_allocates_one_output                      |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_runtime_layouts_and_strided_output                             |      1 |      0 |       0 |        1 |
| tests/test_mul.py                                                      | test_mul_inplace_strided_broadcast_once                                 |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num                                                         |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_fake_tensor_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_fake_tensor_integer_dtypes                              |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_fake_dynamic_shape                                      |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_functional_fake_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_meta_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_fake_tensor_noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_under_torch_compile                                     |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_under_torch_compile_noncontiguous                       |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_under_torch_compile_integer_dtype                       |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                                   | test_native_channel_shuffle                                             |      1 |      0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative                                                           |      1 |      0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative_low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_accuracy_nested_tensor_size                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_from_strided_buffer                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_empty_nested                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_scalar_nesting                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_cpu_nested                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_non_nested_error                                |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_registered_on_autograd_key                      |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter                                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_                                                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out_none                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_inplace_is_self                                          |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_rejects_out                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_edge_values                                              |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_infinity                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_small_values                                             |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero                                                            |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_exact_storage_and_tuple_axes                               |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_uses_aten_output_strides                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_dynamic_tile_boundaries                                    |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_matrix_all_and_one_missing                                 |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_dispatch_and_compute                                               |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_leaf_not_modified                                                  |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_zero_gradient_ownership                                            |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_generator_dense_grad_and_version                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_zero_backward_active_stream                         |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot                                                            |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_inference_mode                                             |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_wide                                                       |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_offset_and_reuse                                           |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                                      | test_pad                                                                |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_uses_cropped_region                               |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_negative_crop_on_strided_view                     |      1 |      0 |       0 |        1 |
| tests/test_patch_util.py                                               | test_vllm_extension_legacy_and_stable_abi_fallback                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_tiles                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_max_grid               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_balance_grid_defaults_off                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_accepts_balance_grid_opt_in                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_covers_each_tile_once                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_generated_wrapper_source_and_runtime_partition       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_cache_isolation                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_real_kernel_covers_non_power_of_two_tail             |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor_                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_torch_compile                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_torch_compile_training                                         |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_torch_compile_inference_mode                                   |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_torch_compile_dispatches_gems_kernel                           |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_abstract_never_launches                                        |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_fake_backward_never_launches                                   |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_meta_matches_kernel                                            |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_integer_base_keeps_its_result_type                             |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_graph_ops_match_eager_gradients                                |      1 |      0 |       0 |        1 |
| tests/test_randn.py                                                    | test_randn                                                              |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_dispatch_and_autograd                                   |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal                                                         |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_                                                        |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_functional                                     |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_division_keeps_input_precision                                |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_pointwise_backward_and_strided_upstream_gradient              |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu                                                               |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_                                                              |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_boundary                                             |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_registered_fallthrough                               |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_nan_result                                           |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward_grad_input                              |      1 |      0 |       0 |        1 |
| tests/test_resolve_conj.py                                             | test_resolve_conj                                                       |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell                                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_zero_sized                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_invalid_input                               |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_autograd_graph                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_keyword_arguments                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval                                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval                                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_sampling                                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_sampling                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_generator                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_generator                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval_is_side_effect_free                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_is_side_effect_free                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_aliasing                                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_aliasing                                  |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_non_contiguous                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_invalid_args                                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_invalid_args                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_ascend                                      |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_ascend                              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides_ascend                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides_ascend                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_stream_advances_ascend              |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_high_seed_ascend                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend             |      1 |      0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                                         | test_rwkv_mmsparsity                                                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add                                                 |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add_                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply_                                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_vjp                                                                |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_registered_forward_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_index_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_fresh_gradients                                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_saved_tensor_hook_layout                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_supplied_gradient                                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_preserves_native_layout                             |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_forward_preserves_storage_layout                                   |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_output_inplace_mutation_then_backward                              |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_dense_fused_forward_with_strided_source                            |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_plan_cache_is_bounded                                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_predictor_dependency_failure_is_shared_across_models               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_predictor_preflight_initializes_once_under_concurrency             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_missing_fused_model_keeps_unfused_model_enabled                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_ascend_sharing_is_opt_in_per_tuner                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_native_model_miss_does_not_disable_shared_lookup                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_libtuner_sharing_option_separates_best_config_cache                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_failure_isolates_platform_dtype_and_recovery                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_identity_discovery_failure_recovers_without_stale_state            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_direct_tuner_retry_bypasses_best_config_cache                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_dispatch_switches_only_for_current_model                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_preserves_base_and_overlays_children     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_duplicate_children               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_unexpected_new_identity          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_unexpected_final_identity        |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_wide_integer_columns                                     |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_strided_out_dispatch                                     |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_column_batches                                           |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_fixed_row_gemm_handles_tiny_m                                      |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_dense_transpose_detection_matches_torch                            |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_fp16_router_gemm_uses_ppu                                          |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_fp16_nt_router_gemm_without_aiu                                    |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_mm_reuses_column_major_gemv                                        |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_addmm_column_major_gemv_split_k                                    |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                          | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                            | test_scaled_mm_v2                                                       |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                            | test_scaled_mm_v2_bias                                                  |      0 |      0 |       1 |        1 |
| tests/test__scaled_mm_v2.py                                            | test_scaled_mm_v2_vs_torch                                              |      0 |      0 |       1 |        1 |
| tests/test_acos.py                                                     | test_acos_backward_fused_kernel_count                                   |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_fused_kernel_count                                  |      0 |      0 |       1 |        1 |
| tests/test_addmv.py                                                    | test_addmv_backward_fp64_cancellation                                   |      0 |      0 |       1 |        1 |
| tests/test_all.py                                                      | test_all_dim_keeps_nvidia_dense_provider                                |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_non_contiguous                                          |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                            | test_w4a8_g128_matches_reference                                        |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                            | test_w4a8_g128_decode_is_repeatable                                     |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_zero_backward_cached_launch_uses_forward_stream                    |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_bernoulli_tensor_backward_cached_stream                            |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                                      | test_tensor_probability_double                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8                                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8_graph_replay                                              |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8_einsum_graph_full_range                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_mthreads_bmm_w8a8_channel_dispatch                                 |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_bmm_w8a8_rejects_mixed_fp8_int8                                    |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_channel_int8_bmm_keyword_config                                    |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                                 | test_channel_int8_bmm_input_contract                                    |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                                    | test_clone_preserve_format_layout                                       |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                                    | test_clone_under_torch_compile                                          |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                                    | test_clone_wide_flat_offsets                                            |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_broadcast                                         |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward                                                   |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_matches_parts                                     |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_reduces_parts                                     |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_noncontiguous_grad                                |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_permuted_3d                                       |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_empty                                             |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_no_shared_storage                                 |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_conjugated_grad                                   |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                         | test_complex_backward_rejects_invalid_broadcast                         |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward.py                              | test_convolution_double_backward                                        |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_mthreads_cumsum_dense_transpose_output_layout                      |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_mthreads_cumsum_widened_loads                                      |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_mthreads_functional_row_scan_dtype_and_strided_view                |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_view_rounding                                               |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_scalar                                                      |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_cumsum_scalar_invalid_dim                                          |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                                   | test_kunlunxin_cumsum_dtype_layout_contract                             |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                                        | test_embedding_renorm_kunlunxin_requires_grad                           |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                                        | test_embedding_renorm_kunlunxin_strided_indices                         |      0 |      0 |       1 |        1 |
| tests/test_embedding_renorm_.py                                        | test_embedding_renorm_kunlunxin_index_bounds                            |      0 |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                               | test_accuracy_fp8_einsum                                                |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_reservations_interoperate_with_native_rand           |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_large_64bit_indexing                                 |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                                            | test_fused_dropout_rejects_graph_capture_without_consuming_rng          |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_bin_edge_precision                    |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_zero_total                    |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_signed_weights                |      0 |      0 |       1 |        1 |
| tests/test_index_put_impl_.py                                          | test_kunlun_nonleading_broadcast_overwrite                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm_backward.py                                      | test_gcu300_backward_operand_layout                                     |      0 |      0 |       1 |        1 |
| tests/test_less_equal_.py                                              | test_less_equal_scalar__fp8_rejected                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_lu_factor.py                                         | test_linalg_lu_factor_zero_pivot_no_pivot_dense                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_float64_tolerance_precision            |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_official_dtype_contract                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_tolerance_precision                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper   |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_deflated               |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales         |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum      |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_batched                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                       | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable             |      0 |      0 |       1 |        1 |
| tests/test_minimum.py                                                  | test_minimum_backward_device_guard                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_repeated_outputs                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_prequantized                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_large_k_scales                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_skinny_epilogue                               |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_dense_reuse                                   |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_graph_updates                                          |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_scalar_graph_updates                          |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_empty                                                  |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_output_dtype                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_independent_and_invalid_out                            |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_broadcast                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_invalid_inputs_and_scales                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_scalar_shapes                                          |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_default_dtype                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_invalid_epilogue                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_mthreads_strided_epilogue                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_external_scales                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_torch_interface                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                                              | test_mm_w8a8_fp8_hopper_torch_rowwise                                   |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_fp8                                                            |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_mthreads_fp8_overflow                                          |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_fp8_                                                           |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_contiguous_alias_expanded                                      |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_complex                                                |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_float_tensor                                           |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_int_tensor                                             |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_complex_int_scalar                                             |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2        |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_metax_fp8_broadcast_signed_zero                                |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_metax_fp8_scalar_signed_zero                                   |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_metax_e5m2_overflow_rounding                                   |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_outer_broadcast_survives_int_only_next_power_of_2              |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_evas_mul_wide_integer                                              |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_basic                                                 |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_broadcast                                             |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_noncontiguous_and_selective                           |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_mixed_dtype                                           |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_registered_dispatch                                   |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_small_numel_wide_storage_span                                  |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_mul_wide_nd_stride_after_narrow_layout                             |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_hopper_head_mul                                                    |      0 |      0 |       1 |        1 |
| tests/test_mul.py                                                      | test_train_heads                                                        |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_special_values                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_storage_offset                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_fallback                                          |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_scalar_delegates                                  |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_metadata_delegates                                |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_fake_tensor_complex_autograd_rejected                   |      0 |      0 |       1 |        1 |
| tests/test_negative.py                                                 | test_negative_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_complex_strided_predicate                                  |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_musa_compact_provider                                      |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_wide_column_offsets                                        |      0 |      0 |       1 |        1 |
| tests/test_normal_backward_.py                                         | test_nondefault_stream                                                  |      0 |      0 |       1 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_c588_dispatch                                              |      0 |      0 |       1 |        1 |
| tests/test_randn.py                                                    | test_randn_large_output_offsets                                         |      0 |      0 |       1 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_single_kernel                                  |      0 |      0 |       1 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_single_kernel                                        |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_complex_rejected                            |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train                                             |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train                                     |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides                                    |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides                            |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_multi_device_ascend                 |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_current_stream_and_hooks                                  |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_operand_device_guard                                |      0 |      0 |       1 |        1 |
| tests/test_pow.py                                                      | test_pow_torch_compile_tensor_tensor_frozen_operand                     |      0 |      1 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_real_tensors_keep_triton                                       |      0 |      1 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_noncontiguous                                        |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                         |    557 |      3 |     161 |      721 |
|                       filepath                       |                            function                            | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_silu.py                                   | test_silu                                                      |      1 |       0 |        1 |
| tests/test_silu.py                                   | test_silu_edge_cases                                           |      1 |       0 |        1 |
| tests/test_silu.py                                   | test_silu_forward_backward_edge                                |      1 |       0 |        1 |
| tests/test_silu.py                                   | test_silu_                                                     |      1 |       0 |        1 |
| tests/test_silu.py                                   | test_silu_backward                                             |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | test_slice_scatter                                             |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | testslice_scatter_with_self_overlapping_input                  |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | test_slice_scatter_normalized_bounds                           |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | test_slice_scatter_empty_input                                 |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | test_slice_scatter_normalized_src_shape                        |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d                                     |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_bias                                |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_strided_bias                        |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_output_padding_dilation             |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_scalar_stride                       |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort                                                      |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_packed_merge_reuses_int64_index_buffer                    |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable                                               |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable_odd_hiddensize                                |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims_zero_nnz               |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims_fill_matches_validated |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_single_diagonal                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_multiple_diagonals                                |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_various_offsets                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_non_square                                        |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_empty                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_layouts                                           |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_1d_scalar_promotion                               |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_offsets_dtype                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_duplicate_offsets                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln                                           |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out                                       |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_edge_cases                                |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_small_int                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out_small_int                             |      1 |       0 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward                                      |      1 |       0 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward_strides                              |      1 |       0 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward_export                               |      1 |       0 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward_edges                                |      1 |       0 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_double_backward                               |      1 |       0 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_forward_only_override                         |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp                                         |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_multi_dim                               |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_single_element                          |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_large_values                            |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_negative_large_values                   |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_all_negative_inf                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_zeros                                   |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_extreme_mixed                           |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t                    |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t_scalar_n           |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward                                     |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward_non_contiguous                      |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward_torch_dispatch_q_only               |      1 |       0 |        1 |
| tests/test_special_zeta_backward.py                  | test_special_zeta_backward_s_not_implemented                   |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward                                              |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_alpha                                        |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_needs_input_grad                             |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_real_scalar                                  |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_conjugate_semantics                  |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_registered_dispatch                          |      1 |       0 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_cpu_isolation_while_enabled                  |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy                                           |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_out                                       |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_edge_shapes                               |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_rejects_3d_and_above                      |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_out_edge_shapes                           |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer_as_is                                       |      1 |       0 |        1 |
| tests/test_tensor_wrapper.py                         | test_strided_buffer_slice                                      |      1 |       0 |        1 |
| tests/test_tile.py                                   | test_tile                                                      |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_1d                                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_same_shape                                    |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_dim                                           |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_non_contiguous                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_broadcasting                                  |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mismatched_length                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_invalid_dim                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_empty_dim_skips_length_check                  |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_zero_size                                     |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mixed_dtype                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_y_broadcasting                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_pair_broadcasting                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_empty                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered                                    |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide                                               |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_small_int                                     |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_broadcast_singleton_axis                      |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_inplace_router_normalization                  |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_inplace_singleton_tensor                      |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_                                              |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_out                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_scalar                                 |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_scalar_                                |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_scalar_tensor                                 |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_dispatch                               |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_inplace_dispatch                       |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_                                                  |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform                                                   |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_rejects_inverted_interval                         |      1 |       0 |        1 |
| tests/test_uniform.py                                | test_uniform_upper_bound_zero                                  |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_vjp                                                       |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_registered_forward_backward                               |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_broadcast_integer_indices                                 |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_index_autograd                                            |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_backward_bounds_atomic_writes                             |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_cpu_index_and_input_version                               |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py                  | test_registered_unsafe_index_gradient                          |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                  | test_upsample_bicubic2d_aa_backward                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                     | test_upsample_nearest1d                                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py     | test_value_selecting_reduction_backward                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py     | test_value_selecting_reduction_backward_max_dim                |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py     | test_value_selecting_reduction_backward_min_dim                |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward                                             |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_stride2                                     |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_noncontiguous                               |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_odd_sizes                                   |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_empty                                       |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_rejects_shape_mismatch                      |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_rejects_non_scalar_grad                     |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_forward_backward_reaches_gems                        |      1 |       0 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_keeps_cpu_autograd                          |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self                                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar                                         |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar_other                                   |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out                                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out_cross_device                               |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_strided_storage                   |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_boundaries                        |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_scalar                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_overlapping_output_rejected       |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_graph_reloads_inputs              |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_invalid_broadcast_raises_runtime_error              |      1 |       0 |        1 |
| tests/test_silu.py                                   | test_metax_silu_forward_contract                               |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_grid_balance_shapes                            |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_empty                                          |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_special_values                                 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_noncontiguous_uses_common_fallback             |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_public_path_record                             |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_inplace_keeps_alias                            |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_direct_backward_stays_common                   |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_registrar_scope                                |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_supported_contiguous_uses_single_route         |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_metax_silu_large_noncontiguous_uses_generic_fallback      |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_fake_tensor_dispatch                                 |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_fake_dynamic_shape                                   |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_functional_fake_tensor                               |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_meta_tensor                                          |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_under_torch_compile                                  |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_under_torch_compile_no_grad_modes                    |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_fake_tensor_noncontiguous                            |      0 |       1 |        1 |
| tests/test_silu.py                                   | test_silu_under_torch_compile_noncontiguous                    |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_scalar                                               |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_empty                                                |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_kunlunxin_empty_sort_returns_fresh_contiguous_outputs     |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_invalid_dim                                          |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_singleton_does_not_alias_input                       |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_singleton_noncontiguous_input                        |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_rejects_oversized_logical_extent                     |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_preserves_signed_zero_bits                           |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero    |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_nan_ordering_is_path_independent                     |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_kunlunxin_packed_sort_preserves_signed_zero_and_nan_bits  |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_hygon_radix32_preserves_nan_and_signed_zero               |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_metax_radix_preserves_nan_and_signed_zero                 |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_metax_dense_int64_merge_large_row_ties                    |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_hygon_long_wide_int64_key_path                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_of_domain              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_small_int                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_rejects_fp8                |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_small_int              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_rejects_fp8            |      0 |       1 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_float8                                    |      0 |       1 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward_negative_views                       |      0 |       1 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward_fp64_near_zero                       |      0 |       1 |        1 |
| tests/test_special_i1e_backward.py                   | test_special_i1e_backward_fp64                                 |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py      | test_stage_deepseek_v4_mega_moe_inputs_accuracy                |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py      | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size |      0 |       1 |        1 |
| tests/test_sub_backward.py                           | test_sub_backward_complex_scalar                               |      0 |       1 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_edge_shapes_fp8                           |      0 |       1 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer                                             |      0 |       1 |        1 |
| tests/test_tensor_wrapper.py                         | test_typed_pointer_reinterpret_with_offset                     |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_fp64                                          |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex                                       |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex_mixed                                 |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward                                      |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_single_point                         |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered_complex                            |      0 |       1 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_backward_complex                                     |      0 |       1 |        1 |
| tests/test_vdot_backward.py                          | test_vdot_forward_backward_complex_reaches_gems                |      0 |       1 |        1 |
| TOTAL                                                |                                                                |    133 |      59 |      192 |
