|                             filepath                              |                                function                                 | passed | failed | skipped | xfailed | SUBTOTAL |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | ------: | -------: |
| tests/core/test_benchmark_recording.py                            | test_supported_timings_survive_partial_skips                            |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_later_parameter_cannot_hide_failure                                |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_teardown_failure_overrides_successful_call                         |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_all_skipped_parameters_remain_skipped                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_reference_only_reporting_is_unchanged                              |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                            | test_recording_disabled_leaves_results_untouched                        |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_preserves_values_and_metadata                           |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_observes_view_values_without_mutation                   |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_changed_values                                  |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_wrong_shape                                     |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_wrong_dtype                                     |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_rejects_wrong_device                                    |      1 |      0 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                               | test_comparison_allows_host_only_contracts                              |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py         | test_official_triton_replay_uses_fixed_retry_count                      |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py         | test_official_triton_vendor_backend_uses_graph_replay                   |      1 |      0 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py         | test_official_triton_unsupported_replay_falls_back_to_event             |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_alias                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_level                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_non_float_dtypes                               |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_no_active_level                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_shape_mismatch                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_non_contiguous                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_double_dual_rejected                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_dispatch_stability                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_requires_grad_primal                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_reentry_guard_requires_inference_mode          |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_inference_mode                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override         |      1 |      0 |       0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_registration_wiring                            |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_non_dual                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_level_ignored_for_non_dual                   |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_non_contiguous                               |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_offset_and_expanded                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_transposed                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_level0                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_invalid_level_for_dual                       |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_level_is_scoped                         |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_strided                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_requires_grad                                |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_no_grad_mode                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_inference_tensor                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_mutation_through_view                        |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_mutation_through_tangent                     |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dispatch_stability                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_return_structure                             |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_vf_binding                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_dual_dtype_behavior                          |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_empty_and_size_one                           |      1 |      0 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                        | test_accuracy__unpack_dual_registry_wiring                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_forward                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_forward_no_indices                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_int_output_size                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_nan                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_ties                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_all_negative                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_mixed_sign                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_all_zero                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_out                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_registered_dispatch                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_broadcast                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_single_input                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_addr_.py                                               | test_addr_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                                | test_amin                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_backward                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_backward_ties                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_backward_registered_dispatch                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_backward_noncontiguous_and_nan                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_arange_start.py                                        | test_arange                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_arange_start.py                                        | test_arange_start_dtype_inference                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_arange_start.py                                        | test_arange_start_float_args_follow_default_dtype                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_non_inner_padding                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_assert_async.py                                        | test_assert_async                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                            | test_attention_mask_broadcast_gqa                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                                    | test_batch_norm_elemt                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                  | test_bitwise_and_tensor                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                  | test_bitwise_and_tensor_                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift_                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__shapes                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__ranges                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__counts                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__broadcast                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                                | test_bitwise_right_shift__bools                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_right                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_int32                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_boundary_cases                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_bucketize.py                                           | test_bucketize_noncontiguous_input                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_complex_real_component                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_non_contiguous                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_out                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_nan_inf                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_backward                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_rejects_empty_list                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_rejects_non_tensor                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_rejects_1d_matrix                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_rejects_3d_tensor                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_rejects_mismatched_dims                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_rejects_int_dtype                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_chain_matmul.py                                        | test_chain_matmul_out_rejects_wrong_dtype                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward_one_sided                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward_expanded_grad                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward_noncontiguous_input                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward_nan_and_boundary                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward_rounded_bounds                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_clamp_backward.py                                      | test_clamp_backward_integer_bounds                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_large_rows                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_col2im.py                                              | test_col2im_backward_expanded_grad                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_fp32                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_half                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                           | test_conv_depthwise2d_backward_non_contiguous                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                          | test_convert_weight_to_int4pack                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_out                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_byte                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_value_ranges                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_out_value_ranges                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign__value_ranges                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_params                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_out_params                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign__params                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_copysign.py                                            | test_copysign_broadcast                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_default_dim                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_noncontiguous_input_and_out                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_rejects_different_input_ranks                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_multi_tile                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_empty                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_out                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_keeps_declared_name_when_backend_is_available                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_uses_registered_privateuse1_name                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_env_override_wins                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_device_name_resolution.py                              | test_falls_back_to_declared_name_without_privateuse1                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_functional                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_non_contiguous                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_negative_input                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_igamma_precision                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_digamma_backward.py                                    | test_digamma_backward_use_gems_entry                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_low_precision                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_value_ranges                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_low_precision_value_ranges                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_broadcast                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_sentinel_divisors                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_scalar_params                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_divide.py                                              | test_divide_scalar_params_low_precision                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_channelwise                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_groupwise                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_noncontiguous                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_rounding_and_nibbles                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_invalid                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_compile                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_embedding_renorm_.py                                   | test_embedding_renorm_                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_equal.py                                               | test_equal                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_equal.py                                               | test_equal_integer_precision                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_moments                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_exponential.py                                         | test_exponential_far_left_tail                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty          |      1 |      0 |       0 |       0 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn_default_s                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_non_float                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_low_precision                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_noncontiguous                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_fliplr_rejects_inputs_with_fewer_than_two_dims                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_range                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_identity_layout                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_fliplr.py                                              | test_accuracy_fliplr_range_noncontiguous                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_foreach_reduction_large.py                             | test_large_foreach_reduction_on_device                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_zero_size                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_duplicate_dim                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                                  | test_fused_add_rms_norm                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_gather_block_quantized.py                              | test_gather_block_quantized                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_scalar                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_out                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_scalar_out                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_accuracy                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_large_weight_offset                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_core_api                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_invalid_core_limit                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_core_api_unavailable                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_group_boundaries                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_rejects_invalid_group_list_type                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_grouped_matmul.py                                      | test_grouped_matmul_rejects_invalid_metadata                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward_grad_input                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_dense_family             |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_sparse_family            |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_opaque                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                    | test_accuracy_has_compatible_shallow_copy_type_cross_family             |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_basic                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_with_range                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_density                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_empty                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_histogramdd.py                                         | test_histogramdd_degenerate_range                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0                                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0_                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0_out                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_i0.py                                                  | test_i0_backward                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_int8                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_range                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_broadcast_shift_counts                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_broadcast                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_scalar_shift                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_ilshift.py                                             | test_ilshift_zero_count_range                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_functional                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_multi_index                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_none_slot                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_bool_mask                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_negative_index                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_matches_autograd_grad                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_index_put_impl_backward_.py                            | test_index_put_impl_backward_no_index_identity                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_batch                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_requires_pivoting                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_identity_product                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_noncontiguous                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_empty                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_inverse.py                                             | test_inverse_unsupported_dtype                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_isfinite.py                                            | test_isfinite                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_isfinite.py                                            | test_isfinite_ascend_large_shapes                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                      | test_jagged_to_padded_dense_forward                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py                      | test_jagged_to_padded_dense_forward_padding                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_out                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_leaky_relu.py                                          | test_leaky_relu_backward                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_uses_process_local_lock                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_replaces_inherited_lock                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_fork_child_first_calls_share_one_lock                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_environment_controls_operator_selection                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_environment_matrix                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_defers_missing_package_handling_to_policy              |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_public_operator_selection                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtune_registered_include_group                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_legacy_fallback_honors_operator_include                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_expanded_request_does_not_probe_platform_package                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_operator_rejects_invalid_cost_model_setting                |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_disabled_flagtune_does_not_probe_platform_package                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled           |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuning_mode_rejects_non_binary_environment_values                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_libtuner_switches_default_expanded_and_cost_model          |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libtuner_apply_defers_model_availability_to_policy                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_official_triton_libtuner_uses_unadapted_routes                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_decorator_cascade                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_pass_kernel_arg_via_kw                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_kernel_arg_apply_default                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_threadsafety                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_descriptor_cache_key_uses_resolved_type                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_descriptor_cache_key_without_descriptor_module                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_model_bundle_missing_error_supports_older_flagtree                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_without_vendor_hook                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_with_hygon_backend                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_normalizes_descriptor_arguments                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_run_normalizes_keyword_descriptors                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_orders_specialization_then_dns_then_constexpr         |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_key_buckets_integers_by_triton_width                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_launch_options_key_selects_compile_options                |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libentry_run_separates_compile_options                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_hash_generation                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_hash_changes_when_dependency_modified                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled      |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_official_triton_treats_model_annotation_as_unadapted               |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_operator_fuse_invalidates_existing_dispatch_caches                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_legacy_fallback_prunes_and_restores_tuner_state                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled            |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_rejects_illegal_launches                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_bench_treats_backend_compile_error_as_non_candidate                |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_bench_still_raises_backend_compile_error_when_strict               |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_cost_model_policy                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_retries_pruned_expanded_space                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_success_count_tracks_finite_uncached_benchmarks          |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol       |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_protocol_stays_explicit                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_replay_fallback_reuses_event_config_cache_namespace                |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_config_cache_namespace_separates_replay_protocols                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_adapted_config_cache_namespace_separates_tuning_modes              |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_config_reuses_kernel_context_and_bypasses_caches         |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_run_holds_tensor_arguments_weakly                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_benchmark_config_rejects_released_tensor_context                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_libcache_vllm_signal_scenario                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_libentry.py                                            | test_tuner_releases_input_after_failure                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_partial_grad                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_noncontiguous                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_large_reduction                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_empty                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_reused_graph_unaligned_gradient              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                                   | test_linalg_ldl_factor                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve_batched                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot_out                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot_out_noncontiguous                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_error_linalg_multi_dot_requires_two_tensors                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_ind2                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_ind1                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_non_spd                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_zero_diagonal_pivot                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_blocked_path                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_ind3                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_ind1_higher_dim                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_singular                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_out                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_non_positive_ind                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_invalid_input                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_non_contiguous                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_non_spd_blocked_path                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_blocked_path_singular                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_input_not_mutated                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_out_overwrites_and_non_contiguous                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_permutation_4x4                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_degenerate_leading_block                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_out                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_special_values                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_empty                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_noncontiguous                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_int_promotes_to_float                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_backward                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_backward_expanded_grad                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_log10.py                                               | test_log10_backward_special_values                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_log_sigmoid.py                                         | test_log_sigmoid                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_logical_and.py                                         | test_logical_and                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_logical_and.py                                         | test_logical_and_                                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_accuracy_logsumexp_backward                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_logsumexp_backward_matches_aten_composite                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_accuracy_logsumexp_backward_large_and_neg_inf                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_accuracy_logsumexp_backward_non_contiguous                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_accuracy_logsumexp_backward_empty_reduction                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_logsumexp_backward_no_grad_input                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_accuracy_logsumexp                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_logsumexp.py                                           | test_logsumexp_backward_high_rank_and_duplicate_dims                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                 | test_margin_ranking_loss                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                 | test_margin_ranking_loss_backward                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_matmul_bias_activation.py                              | test_matmul_bias_activation                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_max_pool3d.py                                          | test_max_pool3d                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_max_pool3d.py                                          | test_max_pool3d_autograd                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_mish.py                                                | test_mish                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_mish.py                                                | test_mish_                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_mish.py                                                | test_mish_backward                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_moe_load_balance_loss_matches_reference                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_tle_path_with_irregular_large_shape                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_noncontiguous_logits_and_mask                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_all_masked_tokens_return_zero                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_default_top_k_is_two                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_moe_load_balance_loss.py                               | test_moe_load_balance_loss_validation                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply_                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply_tensor_scalar_                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__spec_float                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__spec_int                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__spec_broadcast                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply_tensor_scalar__spec                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_dim                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_dim_out                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_out                                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_nansum.py                                              | test_nansum_edge                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg_                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg_bf16_small_tensor                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg__bf16_small_tensor                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_neg.py                                                 | test_neg_bf16_preserves_signed_zero                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                | test_nested_tensor_from_mask_left_aligned                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                | test_nested_tensor_from_mask_left_aligned_edge                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_new_ones.py                                            | test_new_ones                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_new_ones.py                                            | test_new_ones_different_size                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_nll_loss_nd.py                                         | test_nll_loss_nd_forward                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_nll_loss_nd.py                                         | test_nll_loss_nd_backward                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_float_float_                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_float_tensor                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_tensor_float                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_honors_generator                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_normal.py                                              | test_normal_tensor_tensor                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T                                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_shares_storage                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_low_rank_distinct_object                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_noncontiguous                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_strided_and_expanded                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_autograd                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_rejects_non_tensor                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_pad.py                                                 | test_pad                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_patch_util.py                                          | test_vllm_extension_legacy_and_stable_abi_fallback                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_backward                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_dispatch_and_compute                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_zero_gradient_ownership                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_zero_gradient_is_dense_writable_and_fresh                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_input_value_mutation_does_not_invalidate_zero_derivative           |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_inference_has_no_backward_plan_or_saved_input                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_zero_backward_active_backend_stream                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_rand.py                                                | test_rand                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_real.py                                                | test_real_uses_flag_gems_view_path                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_real.py                                                | test_real_complex_view_semantics                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_real.py                                                | test_real_noncontiguous_complex_view                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_real.py                                                | test_real_non_complex_returns_input                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_real.py                                                | test_real_float8_returns_input                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_real.py                                                | test_real_conjugate_view_version_tracking                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_reglu.py                                               | test_reglu                                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                          | test_replication_pad1d_backward                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                          | test_replication_pad1d_backward_grad_output_dtype_mismatch              |      1 |      0 |       0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                          | test_replication_pad1d_backward_grad_input_takes_input_options          |      1 |      0 |       0 |       0 |        1 |
| tests/test_resize_output.py                                       | test_resize_output                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_forward_modes                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_comprehensive_forward_shapes                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_large_hidden                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_dropout_one                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_data                                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_rnn_tanh.py                                            | test_rnn_tanh_data_dispatch                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu_                                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__custom_bounds                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__inplace                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__training                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_rrelu_.py                                              | test_rrelu__non_contiguous                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                                      | test_accuracy_rwkv_kafusion                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py     | test_scaled_dot_product_fused_attention_overrideable                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_prod_launch_boundary                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce                                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_                                                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_high_dim                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce__high_dim                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_high_dim                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_high_dim_active_prefix                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce__high_dim_active_prefix                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_high_dim_active_prefix                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_5d_canonical_gate                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_empty                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce__empty                                              |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_empty                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_noncontiguous                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_high_contention                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_nan                                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_prod_nan                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_invalid_reduce                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_invalid_dim                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_dtype_mismatch                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_prod_partial_blocks                                 |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_inplace_prod_partial_blocks                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_out_prod_partial_blocks                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_two_                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_set_.py                                                | test_set_source_tensor                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_set_.py                                                | test_set_source_tensor_storage_offset                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_set_.py                                                | test_set_default                                                        |      1 |      0 |       0 |       0 |        1 |
| tests/test_sin.py                                                 | test_sin                                                                |      1 |      0 |       0 |       0 |        1 |
| tests/test_sin.py                                                 | test_sin_                                                               |      1 |      0 |       0 |       0 |        1 |
| tests/test_slow_conv_dilated3d_backward.py                        | test_slow_conv_dilated3d_backward                                       |      1 |      0 |       0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus                                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus_backward                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                            | test_sparse_bsr_tensor_unsafe                                           |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                            | test_sparse_bsr_tensor_unsafe_dtype                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py                            | test_sparse_bsr_tensor_unsafe_skips_index_validation                    |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm                                                          |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm_reduce                                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm_dense_noncontiguous                                      |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm_rejects_dense_sparse                                     |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm_rejects_shape_mismatch                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm_reduce_rejects_non_csr                                   |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_sparse_mm_reduce_rejects_unknown_reduce                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_dispatch_reaches_gems_impl                                         |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_cpu_inputs_fall_back_without_recursing                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_requires_grad_rejected                                             |      1 |      0 |       0 |       0 |        1 |
| tests/test_sparse_mm.py                                           | test_reduce_against_aten_cpu                                            |      1 |      0 |       0 |       0 |        1 |
| tests/test_special_bessel_y0.py                                   | test_special_bessel_y0                                                  |      1 |      0 |       0 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                     | test_dense_transpose_detection_matches_torch                            |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                     | test_fp16_router_gemm_uses_ppu                                          |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                     | test_fp16_nt_router_gemm_without_aiu                                    |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                     | test_mm_reuses_column_major_gemv                                        |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                     | test_addmm_column_major_gemv_split_k                                    |      0 |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                     | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                           | test_act_quant_triton                                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_fp64_denominator                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_fp8_full_reduction                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                                | test_amin__fp8_full_reduction                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                                | test_amin_backward_single_kernel                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_all_nan_full_vocab                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_all_nan_mid_vocab                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_partial_nan_is_in_range                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_small_n_all_nan_is_in_range                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_metax_wide_last_dim                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_metax_wide_fallback                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                            | test_attention_mask_broadcast                                           |      0 |      0 |       1 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                            | test_attention_mask_broadcast_graph                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_bf16_stable_rows.py                                    | test_bf16_stable_rows                                                   |      0 |      0 |       1 |       0 |        1 |
| tests/test_bf16_stable_rows.py                                    | test_torch_sort_stable_dispatches_bf16_rows                             |      0 |      0 |       1 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_strided                                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy                                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy_out                                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_conj_copy.py                                           | test_conj_copy_with_conj_bit                                            |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward                                          |      0 |      0 |       1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_fp64_split                               |      0 |      0 |       1 |       0 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn                                                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn_complex32                                               |      0 |      0 |       1 |       0 |        1 |
| tests/test_fft_irfftn.py                                          | test_fft_irfftn_complex128                                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward                                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_hardshrink_backward.py                                 | test_hardshrink_backward_special_values                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator    |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_enabled_flagtree_policy_propagates_contract_failures               |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_failures_fuse_only_auto                                 |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_auto_source_failure_warns_once_retries_and_recovers                |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure       |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_flagtree_proposer_cache_tracks_resolved_model_version              |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_strict_prune_auto_missing_model_retries_legacy_space               |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_hopper_mm_config_compiles_without_runtime_registration             |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_mul_config_compiles_and_binds_runtime_kernels                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_libentry.py                                            | test_libcache_concurrent_write_on_signal                                |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_cross_backward.py                               | test_linalg_cross_backward_complex                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_small_boundaries                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_integer_dtype_raises                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_linalg_tensorinv.py                                    | test_linalg_tensorinv_complex_dtype_raises                              |      0 |      0 |       1 |       0 |        1 |
| tests/test_multiply_.py                                           | test_multiply__low_precision_fp8                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_numpy_T.py                                             | test_numpy_T_lazy_conj_bit_forwarded                                    |      0 |      0 |       1 |       0 |        1 |
| tests/test_poisson_backward.py                                    | test_nondefault_stream                                                  |      0 |      0 |       1 |       0 |        1 |
| tests/test_real.py                                                | test_real_autograd_view_relation                                        |      0 |      0 |       1 |       0 |        1 |
| tests/test_real.py                                                | test_real_conjugate_nonleaf_inplace_view_replay                         |      0 |      0 |       1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_inplace_extrema_special_values                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_sum_contention                                      |      0 |      0 |       1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                  | test_scatter_reduce_amin_nan_layout                                     |      0 |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                                 | test_accuracy_adaptive_max_pool3d_empty_output                          |      0 |      0 |       0 |       1 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_broadcast_bfloat16_rounding                       |      0 |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                             | test_addcdiv_backward_fused_kernel_count                                |      0 |      1 |       0 |       0 |        1 |
| TOTAL                                                             |                                                                         |    484 |      2 |      54 |       1 |      541 |
|                   filepath                    |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/test_special_expit.py                   | test_special_expit                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_special_x                             |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_n_scalar                              |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_x_scalar                              |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_out                                   |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py      | test_special_modified_bessel_i1                                          |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py      | test_special_modified_bessel_i1_out                                      |      1 |      0 |       0 |        1 |
| tests/test_special_spherical_bessel_j0.py     | test_special_spherical_bessel_j0                                         |      1 |      0 |       0 |        1 |
| tests/test_sqrt.py                            | test_sqrt                                                                |      1 |      0 |       0 |        1 |
| tests/test_sqrt.py                            | test_sqrt_                                                               |      1 |      0 |       0 |        1 |
| tests/test_std.py                             | test_std                                                                 |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes_                                                           |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__negative_dims                                             |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__scalar_and_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__aliasing                                                  |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter                                           |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter_identity                                  |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__invalid_dims                                              |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__expanded_overlap                                          |      1 |      0 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__int_dtypes                                                |      1 |      0 |       0 |        1 |
| tests/test_tan.py                             | test_tan                                                                 |      1 |      0 |       0 |        1 |
| tests/test_tan.py                             | test_tan_                                                                |      1 |      0 |       0 |        1 |
| tests/test_threshold.py                       | test_threshold                                                           |      1 |      0 |       0 |        1 |
| tests/test_threshold.py                       | test_threshold_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                      | test_transpose_                                                          |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                      | test_transpose__non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                      | test_transpose__permuted                                                 |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                      | test_transpose__same_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                      | test_transpose__int_and_bool                                             |      1 |      0 |       0 |        1 |
| tests/test_transpose_.py                      | test_transpose__invalid_dims                                             |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide                                                         |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_broadcast_singleton_axis                                |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_inplace_router_normalization                            |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_                                                        |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_tensor_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_tensor_scalar_                                          |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_scalar_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_tensor_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test_true_divide.py                     | test_true_divide_tensor_inplace_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                         | test_uniform_                                                            |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                         | test_uniform                                                             |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                         | test_uniform_rejects_inverted_interval                                   |      1 |      0 |       0 |        1 |
| tests/test_uniform.py                         | test_uniform_upper_bound_zero                                            |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py | test_upsample_bilinear2d_aa_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py        | test_accuracy__upsample_nearest_exact1d                                  |      1 |      0 |       0 |        1 |
| tests/test_vdot.py                            | test_vdot                                                                |      1 |      0 |       0 |        1 |
| tests/test_xlogy_.py                          | test_xlogy_                                                              |      1 |      0 |       0 |        1 |
| tests/test_xlogy_.py                          | test_xlogy_special_values_                                               |      1 |      0 |       0 |        1 |
| tests/test_xlogy_.py                          | test_xlogy_tensor_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py   | test_special_laguerre_polynomial_l_scalar_float64_precision              |      0 |      0 |       1 |        1 |
| tests/test_unsafe_masked_index.py             | test_unsafe_masked_index                                                 |      0 |      1 |       0 |        1 |
| TOTAL                                         |                                                                          |     61 |      1 |       1 |       63 |
