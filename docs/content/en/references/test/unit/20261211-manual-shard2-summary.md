|                             filepath                             |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_benchmark_recording.py                           | test_supported_timings_survive_partial_skips                            |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_later_parameter_cannot_hide_failure                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_teardown_failure_overrides_successful_call                         |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_all_skipped_parameters_remain_skipped                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_reference_only_reporting_is_unchanged                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                           | test_recording_disabled_leaves_results_untouched                        |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_preserves_values_and_metadata                           |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_observes_view_values_without_mutation                   |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_changed_values                                  |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_wrong_shape                                     |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_wrong_dtype                                     |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_rejects_wrong_device                                    |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                              | test_comparison_allows_host_only_contracts                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py        | test_official_triton_replay_uses_fixed_retry_count                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py        | test_official_triton_vendor_backend_uses_graph_replay                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py        | test_official_triton_unsupported_replay_falls_back_to_event             |      1 |      0 |       0 |        1 |
| tests/test__linalg_det.py                                        | test_accuracy_linalg_det                                                |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_view                                    |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_axis_not_broadcast                      |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_invalid_expand                          |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_dtypes                                  |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_dispatch_stability                      |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_ignores_level                           |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                  | test_accuracy__remove_batch_dim_alias_write_through                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py                      | test__sparse_semi_structured_apply                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py                      | test_sparse_semi_structured_apply_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                                       | test_underscore_weight_norm                                             |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                                | test_accuracy_adaptive_avg_pool1d_forward                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                       | test_adaptive_max_pool3d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                           | test_addcdiv_                                                           |      1 |      0 |       0 |        1 |
| tests/test_addr_.py                                              | test_addr_                                                              |      1 |      0 |       0 |        1 |
| tests/test_alpha_dropout.py                                      | test_alpha_dropout                                                      |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                         | test_and_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                         | test_and_tensor_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                         | test_and_tensor_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                         | test_and_tensor_dtype_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_arccosh_.py                                           | test_arccosh_                                                           |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                             | test_argmin                                                             |      1 |      0 |       0 |        1 |
| tests/test_assert_async.py                                       | test_assert_async                                                       |      1 |      0 |       0 |        1 |
| tests/test_atanh_backward.py                                     | test_atanh_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                         | test_avg_pool2d                                                         |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                         | test_avg_pool2d_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                          | test_batch_norm_backward_elemt                                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats                                                   |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy                                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy_weight                                        |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy_out                                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py                               | test_binary_cross_entropy_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                 | test_bitwise_and_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_tensor.py                                 | test_bitwise_and_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                               | test_bitwise_right_shift_                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                               | test_bitwise_right_shift__shapes                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                               | test_bitwise_right_shift__ranges                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                               | test_bitwise_right_shift__counts                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                               | test_bitwise_right_shift__broadcast                                     |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift_.py                               | test_bitwise_right_shift__bools                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                           | test_channel_int8_bmm                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                           | test_channel_int8_bmm_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                           | test_bmm_w8a8_aligned                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                           | test_bmm_w8a8_einsum_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                           | test_bmm_w8a8_rejects_non_int8                                          |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                           | test_channel_int8_bmm_output_arguments                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_complex_layout                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_complex_noncontiguous_grad                               |      1 |      0 |       0 |        1 |
| tests/test_cast_Half.py                                          | test_cast_Half_autograd                                                 |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_csc                                     |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_csc_batched                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_bsc                                     |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_strided_ccol_1d                         |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_zero_columns                            |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_input_not_mutated                       |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_rejects_non_column_compressed           |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_coo_falls_through_to_native             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_dtype_of_index_storage                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_dispatch_stability                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_device_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_writes_and_returns_out              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_resizes                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_dtype_mismatch                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                                  | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed       |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul                                                       |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_nan_inf                                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_rejects_empty_list                                    |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_rejects_non_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_rejects_1d_matrix                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_rejects_3d_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_rejects_mismatched_dims                               |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_rejects_int_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_chain_matmul.py                                       | test_chain_matmul_out_rejects_wrong_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_value_ranges                             |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_tiny_scale                               |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_f32_scale_edges                          |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_constant                                 |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_inf                                      |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_default_reduce_range                     |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_rejects_nan                              |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_rejects_empty                            |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_rejects_complex                          |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_rejects_fp8                              |      1 |      0 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py                          | test_choose_qparams_per_tensor_rejects_non_tensor                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                       | test_clamp_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                       | test_clamp_tensor_                                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_index_layouts                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_index_layouts                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy                                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out                                               |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_spec_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_spec_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_value_ranges                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_value_ranges                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_empty_bsr                                         |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_empty_bsr                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_unchecked_uncoalesced                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_unchecked_uncoalesced                         |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_nan_inf_values                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_negative_dense                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_negative_csc                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_negative_coo                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_negative_non_tensor                               |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_negative_dense                                |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_negative_coo                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_negative_wrong_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_noncontiguous_source                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                   | test_col_indices_copy_out_noncontiguous_out                             |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test_conj_physical                                                      |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test_conj_physical_complex                                              |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_layout_parity                                       |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_real_does_not_alias                                 |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_conj_bit_input                                      |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_matches_backward_formula                            |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_out_layout_parity                                   |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_out_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_out_resizes                                         |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test__conj_physical_out_rejects_wrong_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test_conj_physical_backward_                                            |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test_conj_physical_backward_expanded_grad                               |      1 |      0 |       0 |        1 |
| tests/test_conj_physical.py                                      | test_conj_physical_backward_noncontiguous_input                         |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                                   | test_conv_depthwise2d                                                   |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_out_int32_grid                     |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_scalar_input                       |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_offset_view                        |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_out                                |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_out_offset_view                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_rejects_non_vector                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_rejects_unsupported_dtype          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_rejects_negative_size              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_rejects_invalid_size               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_rejects_invalid_out_int32          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_coo_to_csr.py                    | test_convert_indices_from_coo_to_csr_rejects_out_dtype_mismatch         |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                           | test_convolution_overrideable                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                           | test_convolution_overrideable_transposed                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_overrideable.py                           | test_convolution_overrideable_out                                       |      1 |      0 |       0 |        1 |
| tests/test_corrcoef.py                                           | test_corrcoef                                                           |      1 |      0 |       0 |        1 |
| tests/test_corrcoef.py                                           | test_corrcoef_1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_corrcoef.py                                           | test_corrcoef_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                    | test_cross_attention_matches_reference                                  |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                    | test_cross_attention_mask_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                    | test_fully_masked_rows_are_exact_zero                                   |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                    | test_noncontiguous_qkv_and_mask                                         |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                    | test_cross_attention_validation_contract                                |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                    | test_head_dimension_upper_bound                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_dropout_pos_rejected                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_dropout_neg_degrades_to_zero              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_attn_bias_shapes                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_dual_dim_bias                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_onesided_cumseq_rejected                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_varlen_rejected                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_value_head_dim                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_transpose.py                        | test_cudnn_convolution_transpose                                        |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin                                                             |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin_with_nan                                                    |      1 |      0 |       0 |        1 |
| tests/test_deg2rad_backward.py                                   | test_deg2rad_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad_backward.py                                   | test_deg2rad_backward_functional                                        |      1 |      0 |       0 |        1 |
| tests/test_deg2rad_backward.py                                   | test_deg2rad_backward_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                         | test_accuracy_diag_embed                                                |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                         | test_diag_embed_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                         | test_diag_embed_backward_default_dims                                   |      1 |      0 |       0 |        1 |
| tests/test_diag_embed.py                                         | test_diag_embed_backward_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                            | test_digamma                                                            |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                            | test_digamma_byte                                                       |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                            | test_digamma_int_rejects_inplace                                        |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                            | test_digamma_value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                            | test_digamma_params                                                     |      1 |      0 |       0 |        1 |
| tests/test_digamma.py                                            | test_digamma_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_tensor_                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_mode_float                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_mode_int                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_mode_float_                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_mode_int_                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_mode_float                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_mode_int                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_mode_float_                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_mode_int_                                               |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_                                                        |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_complex_complex                                                |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_complex_float_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_complex_int_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_out_tensor_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_out_tensor_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_out_scalar_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_mode_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_mode_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_mode_tensor_                                                   |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_mode_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_tensor_low_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_div.py                                                | test_div_scalar_low_precision                                           |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack                                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_int_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_zero_sized                                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_element_order                                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_nan_inf                                                     |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_dtype_promotion                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_real_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_mismatched_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_empty_list                                          |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_non_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                                   | test_elu_backward_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_elu_backward_out.py                                   | test_elu_backward_out_noncontiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_sparse_backward.py                          | test_embedding_sparse_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                | test_eq_                                                                |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                                | test_eq_scalar_                                                         |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                        | test_expand_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_expand_copy.py                                        | test_expand_copy_same_shape                                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward_clamped         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout                                              |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout_identity                                     |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout_p_one_special_values                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout_empty_returns_input                          |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout_noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout_invalid_probability                          |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout.py                              | test_feature_alpha_dropout_requires_two_dimensions                      |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_accuracy_fill_diagonal_                                            |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_accuracy_fill_diagonal__wrap                                       |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_accuracy_fill_diagonal__noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view             |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_accuracy_fill_diagonal__non_float                                  |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims            |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                                     | test_fill_diagonal__rejects_unequal_higher_dimensions                   |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                               | test_flip_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                               | test_flip_backward_empty_or_singleton                                   |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                               | test_flip                                                               |      1 |      0 |       0 |        1 |
| tests/test_flip.py                                               | test_flip_with_non_dense_input                                          |      1 |      0 |       0 |        1 |
| tests/test_fmax_backward.py                                      | test_fmax_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmax_backward.py                                      | test_fmax_backward_one_input                                            |      1 |      0 |       0 |        1 |
| tests/test_fmax_backward.py                                      | test_fmax_backward_grad_fn                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_operator_markers_are_declared                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_ops                                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_ops_registration_key_exists                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_ops_registration_is_live                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_paired_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_ops_length_mismatch_rejected                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_reduction_orders                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_zero_writes_through_views                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_ops_launch_count_is_independent_of_list_length             |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_int_promotion                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_inplace_rejects_promotion                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_ops_dtype_sets_match_aten                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_bool                                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_add_alpha                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_alpha_keeps_one_launch                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_copy_mixed_dtype                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_max_large_values                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_norm_orders                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_norm_all_zero                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_accuracy_foreach_pow_bool_base                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_pow_list_rejects_bool                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_ops.py                                        | test_foreach_clamp_scalar_rejects_bool                                  |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d.py                              | test_accuracy_fractional_max_pool3d                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__basic                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__options                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__grad_scale                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__found_inf                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__empty                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mixed_empty_and_nonempty                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mismatched_list_lengths                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__mismatched_tensor_properties                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__later_entry_bad_dtype_or_device                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__later_entry_bad_state_step                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__multi_tensor                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__transposed_parity                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adagrad_.py                                     | test_fused_adagrad__internal_overlap_rejected                           |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py                     | test_fused_moving_avg_obs_fq_helper                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper.py                     | test_fused_moving_avg_obs_fq_helper_rejects_non_fp32                    |      1 |      0 |       0 |        1 |
| tests/test_gcd_.py                                               | test_gcd_                                                               |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_values                                                         |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_tile_config                                                    |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_element_order                                                  |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_strided_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_mixed_dtype                                                    |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_invalid_rank                                                   |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_unsupported_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_invalid_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_ger.py                                                | test_ger_non_tensor_operand                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_zeros_4d_small                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_zeros_4d_medium                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_all_padding_modes                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_upsample                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleNearest4D.test_nearest_downsample                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_grid_out_of_bounds_zeros                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_grid_out_of_bounds_border                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_nan_in_grid                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_align_corners_difference                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleEdgeCases.test_identity_grid                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_invalid_input_dimensions                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_invalid_mode                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_invalid_padding_mode                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleValidation.test_bicubic_5d_not_supported                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small_align_corners     |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_all_padding_modes                |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_upsample                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBilinear4D.test_bilinear_downsample                       |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBicubic4D.test_bicubic_zeros_4d_small                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleBicubic4D.test_bicubic_all_padding_modes                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSample5D.test_5d_nearest_zeros_small                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSample5D.test_5d_all_modes_padding                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSample5D.test_5d_bicubic_not_supported                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_1x1_minimum_size                        |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_2x2_small_size                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_4x4_small_size                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_256x256_large_size                      |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_512x512_very_large_size                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_1024x1024_very_large_size               |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor_                                                         |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__byte                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardswish_backward.py                                 | test_hardswish_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_heaviside_.py                                         | test_heaviside_                                                         |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                             | test_accuracy_hstack                                                    |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                             | test_exception_hstack                                                   |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                                            | test_igamma_                                                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_contiguous_suffix                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_                                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_inplace_contiguous_suffix                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_invalid_index                                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_empty_index                                              |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_repeated_indices                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_short_invalid_preserves_input                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_multiblock_bounds                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_int32_wide_bound                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_inplace_rejects_expanded_destination                     |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_bf16_repeated_exact_sum                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_bf16_high_precision_reference                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_alias_byte_ranges                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_empty_validates_alpha                                    |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_layout_contract                                          |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_empty_contract                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_rejects_invalid_metadata                                 |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_scalar_contract                                          |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_alias_contract                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_lazy_negative_values                                     |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_lazy_negative_index                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_inplace_alias_views                                      |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_revalidates_mutated_index                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_rejects_device_mismatch                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_large_source_address                                     |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_bf16_preserves_fp32_alpha                                |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_fp16_rejects_finite_alpha_overflow                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty              |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_singleton_noncanonical_stride                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                          | test_index_add_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py                              | test_index_select_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_index_select_backward.py                              | test_index_select_backward_1d                                           |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr                                                           |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_result_is_independent_of_input_storage                    |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_out_resizes_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_out_writes_through_strided_buffer                         |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_reads_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_per_channel_quantization                                  |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_extreme_qparams                                           |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_storage_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_quantized_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_degenerate_shape                                          |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_out_degenerate_shape                                      |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_rejects_non_quantized_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_rejects_non_tensor_argument                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                                           | test_int_repr_out_rejects_mismatched_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                       | test_is_same_size                                                       |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                       | test_is_same_size_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                                       | test_is_same_size_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                             | test_isreal                                                             |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                             | test_isreal_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                             | test_isreal_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                             | test_isreal_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_isreal.py                                             | test_isreal_conj_bit                                                    |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                                           | test_kthvalue                                                           |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                                           | test_kthvalue_default_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                                           | test_kthvalue_invalid_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_kthvalue.py                                           | test_kthvalue_empty_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                                | test_le_                                                                |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                                | test_le_scalar_                                                         |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                            | test_missing_lgamma_uses_fallback                                       |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                            | test_fallback_lgamma                                                    |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                            | test_lgamma                                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                            | test_lgamma_                                                            |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                            | test_lgamma_byte_                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross_noncontiguous_input_and_out                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross_rejects_different_input_ranks                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                       | test_linalg_cross_conjugated_view                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex_check_errors                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                    | test_linalg_lu_solve                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                    | test_linalg_lu_solve_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_vector_1d                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_vector_nd                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_matrix_2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_matrix_2d_svd                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_matrix_batch                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_keepdim_dtype                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_bad_dim_length_rejected                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_ord_without_dim_requires_1d_2d                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_unsupported_matrix_ord_rejected                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                        | test_fro_on_1d_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_linalg_svd_full_matrices                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_linalg_svd_reduced                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_linalg_svd_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_linalg_svd_orthonormal                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_full_matrices                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_reduced                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_batched                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_compute_uv_false                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_orthonormal                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_driver                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test__linalg_svd_driver_checked_before_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward_matches_native                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward_s_only                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward_none_grads                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward_repeated_values_nan                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                         | test_accuracy_linalg_svd_backward_forward_unchanged                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | test_linspace                                                           |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_dtype_and_endpoints                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_cpu_allocation_options                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_default_and_meta_device                   |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_existing_step_rejection                   |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output           |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_endpoints                            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_allocation_options                   |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                           | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected               |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                                        | test_log_sigmoid                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                        | test_logical_and                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                        | test_logical_and_                                                       |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_accuracy_logsumexp_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_logsumexp_backward_matches_aten_composite                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_accuracy_logsumexp_backward_large_and_neg_inf                      |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_accuracy_logsumexp_backward_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_accuracy_logsumexp_backward_empty_reduction                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_logsumexp_backward_no_grad_input                                   |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_accuracy_logsumexp                                                 |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                          | test_logsumexp_backward_high_rank_and_duplicate_dims                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info                                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info_singular                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info_singular_positions                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info_info_shape                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_info_ignores_nonfinite_pivots                                   |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent               |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info_empty_batch_dimensions                                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                       | test_lu_with_info_exact_zero_pivot_position                             |      1 |      0 |       0 |        1 |
| tests/test_masked_scale.py                                       | test_masked_scale                                                       |      1 |      0 |       0 |        1 |
| tests/test_matmul_bias_activation.py                             | test_matmul_bias_activation                                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d_with_indices.py                            | test_max_pool1d_with_indices                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean                                                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_empty_explicit_dtype                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_empty_rejects_non_floating_input                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_empty_rejects_non_floating_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_dim                                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_dim_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_dim_empty_explicit_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_dim_large_k                                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                               | test_mean_dim_large_innerdim                                            |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                            | test_mhc_post_vs_ref                                                    |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                            | test_mhc_split_sinkhorn                                                 |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                            | test_mhc_pre_vs_ref                                                     |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                            | test_mhc_bwd_vs_ref                                                     |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                            | test_hc_head_fused_kernel_vs_ref                                        |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                                   | test_mkldnn_rnn_layer                                                   |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                                   | test_mkldnn_rnn_layer_direct_wrapper                                    |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                                   | test_mkldnn_rnn_layer_direct_backward                                   |      1 |      0 |       0 |        1 |
| tests/test_mse_loss.py                                           | test_mse_loss                                                           |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                        | test_multinomial_with_replacement                                       |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                        | test_multinomial_with_replacement_1                                     |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                        | test_multinomial_does_not_mutate_input                                  |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                        | test_multinomial_without_replacement                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean                                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_multi_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_dim_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_edge                                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_empty_and_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_zero_sized_free_dimensions                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_real_input_complex_output                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_dtype_downcast                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_invalid_dims                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_out_resizes_and_returns_out                                |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_out_dtype_downcast                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_out_rejects_explicit_dtype_mismatch                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_out_rejects_device_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_complex_input                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_complex_and_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_backward_all_nan_slice                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_out_rejects_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_complex_input_real_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                            | test_nanmean_backward_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_nondefault_stream                                                  |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_batch_norm_small_reduction_precision                               |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_fused_batchnorm_more_seeds                                         |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_native_batch_norm_backward_single_sample                           |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_native_batch_norm_backward_preserves_eval_statistics               |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_native_batch_norm_backward_saved_statistics_follow_native_dispatch |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_empty_spatial_native_cuda_contract                                 |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                                 | test_ne                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                                 | test_ne_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                                 | test_nested_from_padded                                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                                 | test_nested_from_padded_fuse_transform_0213                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                                 | test_nested_from_padded_int_dtypes                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                                 | test_nested_from_padded_non_contiguous_input                            |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                                 | test_nested_from_padded_all_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                   | test_nested_tensor_softmax_with_shape                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                   | test_nested_tensor_softmax_with_shape_full_length                       |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_2d                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_1d                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_lengths                               |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                       | test_nested_view_from_jagged_copy_min_seqlen                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                | test_dispatch_and_compute                                               |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                | test_nondefault_stream                                                  |      1 |      0 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_dense_transpose_detection_matches_torch                            |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                                    | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                         | test_and_tensor_non_contiguous                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                           | test_bmm_w8a8                                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                           | test_bmm_w8a8_graph_replay                                              |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                           | test_bmm_w8a8_einsum_graph_full_range                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                           | test_channel_int8_bmm_keyword_config                                    |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                           | test_channel_int8_bmm_input_contract                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                           | test_cudnn_attention_backward_scale                                     |      0 |      0 |       1 |        1 |
| tests/test_div.py                                                | test_div_scalar__low_precision                                          |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_2048x2048_extreme_large_size            |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_4096x4096_extreme_large_size            |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_5d_64x64x64_large_size                  |      0 |      0 |       1 |        1 |
| tests/test_grid_sample.py                                        | TestGridSampleExtremeSizes.test_5d_128x128x128_very_large_size          |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_accuracy                                            |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_large_weight_offset                                 |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_core_api                                            |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_invalid_core_limit                                  |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_core_api_unavailable                                |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_group_boundaries                                    |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_rejects_invalid_group_list_type                     |      0 |      0 |       1 |        1 |
| tests/test_grouped_matmul.py                                     | test_grouped_matmul_rejects_invalid_metadata                            |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                          | test_index_add_graph_replay                                             |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                            | test_max_pool1d_with_indices_special_values                             |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                            | test_max_pool1d_with_indices_bit_patterns                               |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                               | test_mean_dim_reduce_all                                                |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                               | test_mean_dim_none_keepdim                                              |      0 |      0 |       1 |        1 |
| tests/test_mhc_ops.py                                            | test_hc_head_fused_kernel_vs_vllm                                       |      0 |      0 |       1 |        1 |
| tests/test_native_batch_norm_backward.py                         | test_dispatch_and_compute                                               |      0 |      1 |       0 |        1 |
| TOTAL                                                            |                                                                         |    561 |      1 |      28 |      590 |
|                           filepath                            |                                 function                                 | passed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nonzero.py                                         | test_nonzero                                                             |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                                   | test_normed_cumsum                                                       |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                                   | test_normed_cumsum_output_is_normalized                                  |      1 |       0 |        1 |
| tests/test_ones_like.py                                       | test_ones_like                                                           |      1 |       0 |        1 |
| tests/test_ones_like.py                                       | test_ones_like_empty                                                     |      1 |       0 |        1 |
| tests/test_pad.py                                             | test_pad                                                                 |      1 |       0 |        1 |
| tests/test_patch_util.py                                      | test_vllm_extension_legacy_and_stable_abi_fallback                       |      1 |       0 |        1 |
| tests/test_pixel_shuffle.py                                   | test_pixel_shuffle                                                       |      1 |       0 |        1 |
| tests/test_polygamma.py                                       | test_polygamma                                                           |      1 |       0 |        1 |
| tests/test_polygamma.py                                       | test_polygamma_wide_domain                                               |      1 |       0 |        1 |
| tests/test_polygamma.py                                       | test_polygamma_out                                                       |      1 |       0 |        1 |
| tests/test_polygamma.py                                       | test_polygamma_                                                          |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_backward                                                            |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_product_single_zero_against_float64_derivative                      |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_split_product_with_and_without_zeros                                |      1 |       0 |        1 |
| tests/test_prod_backward.py                                   | test_product_zeros_and_nonfinite_values                                  |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                                  | test_accuracy_quantized_lstm                                             |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                                  | test_accuracy_quantized_lstm_bidirectional                               |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                                  | test_accuracy_quantized_lstm_no_bias                                     |      1 |       0 |        1 |
| tests/test_randint_like.py                                    | test_randint_like                                                        |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal_dispatch_and_autograd                                    |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal                                                          |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal_                                                         |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal_backward                                                 |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal_backward_functional                                      |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal_backward_noncontiguous                                   |      1 |       0 |        1 |
| tests/test_reciprocal.py                                      | test_reciprocal_backward_single_kernel                                   |      1 |       0 |        1 |
| tests/test_relu.py                                            | test_relu                                                                |      1 |       0 |        1 |
| tests/test_relu.py                                            | test_relu_                                                               |      1 |       0 |        1 |
| tests/test_replication_pad1d.py                               | test_replication_pad1d                                                   |      1 |       0 |        1 |
| tests/test_replication_pad1d.py                               | test_replication_pad1d_out                                               |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy                                               |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy_noncontiguous_input                           |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy_broadcast_input                               |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy_storage_offset                                |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy_independent_storage                           |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy_zero_dim                                      |      1 |       0 |        1 |
| tests/test_reshape_copy.py                                    | test_accuracy_reshape_copy_size_mismatch                                 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                        | test_rms_norm                                                            |      1 |       0 |        1 |
| tests/test_rot90.py                                           | test_rot90                                                               |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_eval                                               |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_eval                                       |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_train                                              |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train                                      |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_train_sampling                                     |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_sampling                             |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_generator                                          |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_generator                                  |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_eval_is_side_effect_free                           |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_eval_is_side_effect_free                   |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_aliasing                                           |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_aliasing                                   |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_empty                                              |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_empty                                      |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_non_contiguous                             |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_output_strides                                     |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_output_strides                             |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_invalid_args                                       |      1 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_invalid_args                               |      1 |       0 |        1 |
| tests/test_safe_softmax.py                                    | test_safe_softmax                                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                     |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_prod_launch_boundary                                 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce                                                      |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_                                                     |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out                                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_high_dim                                             |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce__high_dim                                            |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_high_dim                                         |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_high_dim_active_prefix                               |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce__high_dim_active_prefix                              |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_high_dim_active_prefix                           |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_5d_canonical_gate                                    |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_empty                                                |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce__empty                                               |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_empty                                            |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_high_contention                                      |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_nan                                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_prod_nan                                             |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_invalid_reduce                                       |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_invalid_dim                                          |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_dtype_mismatch                                   |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_prod_partial_blocks                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_inplace_prod_partial_blocks                          |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_out_prod_partial_blocks                              |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_two_                                                 |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn                                                                 |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out                                                             |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_                                                                |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_special_values                                                  |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_complex_extreme_values                                          |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_complex_nonfinite_values                                        |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_noncontiguous                                                   |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out_resizes_empty_tensor                                        |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_out_rejects_mismatched_dtype                                    |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_empty                                                           |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_real                                                   |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_complex                                                |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_registered_dispatch                                    |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_zero_complex                                           |      1 |       0 |        1 |
| tests/test_sgn.py                                             | test_sgn_backward_single_kernel                                          |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_backward_mixed_dtype_contract                                       |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_backward_integral_promotion                                         |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_registered_backward_schema                                          |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_out_partial_overlap                                                 |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_native_out                                                          |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_second_derivatives_input_and_incoming_gradient                      |      1 |       0 |        1 |
| tests/test_silu_backward.py                                   | test_double_precision_gradcheck_and_gradgradcheck                        |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_index_autograd                                                      |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_prepared_fresh_gradients                                            |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_prepared_current_stream_and_hooks                                   |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_prepared_saved_tensor_hook_layout                                   |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_slice_supplied_gradient                                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_fused_forward_layout_and_slice_defaults                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_empty_forward                                                       |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_same_device_backend_requirement                                     |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_metadata_only_backward_saves_no_tensors                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py                          | test_output_inplace_mutation_then_backward                               |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm                                                                 |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_sparse_pattern                                                  |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_uncoalesced_duplicate_indices                                   |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_explicit_zero_values                                            |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_non_contiguous_mat                                              |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_zero_sized                                                      |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_low_density                                                     |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_scales_with_nnz_not_dense_size                                  |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_device_mismatch                                                 |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_invalid_inputs                                                  |      1 |       0 |        1 |
| tests/test_smm.py                                             | test_smm_edge_cases                                                      |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_softplus_parameters                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_backward_mixed_dtype_contract                                       |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_backward_integral_promotion                                         |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_backward_scalar_precision                                           |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_registered_backward_schema                                          |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_out_partial_overlap                                                 |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_softplus_backward.py                               | test_native_out                                                          |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_identity                                   |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_prepend                                    |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_expand_sparse_dim                          |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_uncoalesced                                |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_materialises_fresh_storage                 |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py                        | test_sparse_broadcast_to_copy_out                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_infer_size                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_conversion_and_strides                            |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_scalar_values                                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_invalid_inputs                                    |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_coalesced                                         |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_dispatch                                          |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_registration_scope                                |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_mismatched_devices                                |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_autograd                                          |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_pin_memory                                        |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_pin_memory_rejection                              |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_large_reduction                                   |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_size_overflow                                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_cpu_transfer                                      |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_invariant_check                                   |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_explicit_size                                     |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_explicit_validation                               |      1 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_explicit_pin_memory                               |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_strided                                                  |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_sparse_coo                                               |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_sparse_compressed                                        |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_matches_reference_table                                  |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_disjoint_from_native_neighbors                           |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_dispatch_sentinel                                        |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_coexistence                                              |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_bsr_bsc_coverage                                         |      1 |       0 |        1 |
| tests/test_sparse_dim.py                                      | test_sparse_dim_unsupported_layout_parity                                |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py                    | test_sparse_semi_structured_addmm                                        |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_addmm.py                    | test_sparse_semi_structured_addmm_with_alpha_beta                        |      1 |       0 |        1 |
| tests/test_special_bessel_j0.py                               | test_special_bessel_j0                                                   |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_large                                               |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_small_positive                                      |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_negative                                            |      1 |       0 |        1 |
| tests/test_special_digamma.py                                 | test_special_digamma_mid                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                                 | test_special_gammaln                                                     |      1 |       0 |        1 |
| tests/test_special_gammaln.py                                 | test_special_gammaln_out                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                                 | test_special_gammaln_edge_cases                                          |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                   | test_special_legendre_polynomial_p                                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py                   | test_special_legendre_polynomial_p_various_n                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py                      | test_special_modified_bessel_k0                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py                      | test_special_modified_bessel_k0_out                                      |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py          | test_special_shifted_chebyshev_polynomial_t                              |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py          | test_special_shifted_chebyshev_polynomial_t_scalar_n                     |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy                                                       |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy_                                                      |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_special_xlogy.py                                   | test_special_xlogy_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_all_size_one_dims                                           |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_dim                                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_dims                                                        |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_noncontiguous_layout                                        |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_keeps_conjugate_bit                                         |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_result_writes_through_to_input                              |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_backward                                                    |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_out_of_range_dim_raises                                     |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_out_of_range_dims_raises                                    |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_duplicate_dims_raises                                       |      1 |       0 |        1 |
| tests/test_squeeze.py                                         | test_squeeze_rejects_non_tensor                                          |      1 |       0 |        1 |
| tests/test_std.py                                             | test_std                                                                 |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes                                                            |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_negative_dims                                              |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_non_contiguous                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_scalar_and_empty                                           |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_storage_offset_preserved                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_shares_storage                                             |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_autograd                                                   |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_invalid_axes                                               |      1 |       0 |        1 |
| tests/test_swapaxes.py                                        | test_swapaxes_dispatch_reaches_gems_impl                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim                                                      |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_dtypes                                               |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_none                                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_take_along_dim.py                                  | test_take_along_dim_out                                                  |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward                              |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_optional_grads               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_noncontiguous                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_empty                        |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_special_values               |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_is_differentiable            |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_invalid_shape                |      1 |       0 |        1 |
| tests/test_thnn_differentiable_lstm_cell_backward.py          | test_thnn_differentiable_lstm_cell_backward_all_grads_none_short_circuit |      1 |       0 |        1 |
| tests/test_tile.py                                            | test_tile                                                                |      1 |       0 |        1 |
| tests/test_transform_bias_rescale_qkv.py                      | test__transform_bias_rescale_qkv                                         |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_basic                                                     |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_with_reduction                                            |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_broadcast                                                 |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_large_reduction                                           |      1 |       0 |        1 |
| tests/test_trilinear.py                                       | test_trilinear_out                                                       |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw                               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw_with_offset                   |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw_edge_cases                    |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py                    | test_accuracy_underscore_sobol_engine_draw_large                         |      1 |       0 |        1 |
| tests/test_unique_consecutive.py                              | test_accuracy_unique_consecutive                                         |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                              | test_upsample_bicubic2d                                                  |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_dtypes                               |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_precomputed_path                     |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_out                                  |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py                  | test_upsample_lanczos2d_aa_backward_noncontiguous_grad                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py                        | test_accuracy__upsample_nearest_exact1d                                  |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices                                  |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_invalid_indices                  |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_large_batch                      |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_invalid_metadata                 |      1 |       0 |        1 |
| tests/test_validate_compressed_sparse_indices.py              | test_validate_compressed_sparse_indices_dispatch                         |      1 |       0 |        1 |
| tests/test_values.py                                          | test_accuracy_values_coo                                                 |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_mutation_through_view                                        |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_strided_raises                                               |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_sparse_compressed                                            |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_unsupported_layouts_reject_like_native                       |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_non_float_dtypes_alias                                       |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_int_hybrid_alias                                             |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_requires_grad_nondifferentiable_contract                     |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_sparse_requires_grad_view_contract                           |      1 |       0 |        1 |
| tests/test_values.py                                          | test_values_dispatch_stability                                           |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy                                       |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_dtype_mapping                         |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_values                                |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_noncontiguous_batch                   |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_transposed                            |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_high_rank_noncontiguous               |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_expanded                              |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_storage_offset                        |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_independent_storage                   |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_empty                                 |      1 |       0 |        1 |
| tests/test_view_as_complex_copy.py                            | test_accuracy_view_as_complex_copy_error_paths                           |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward                                 |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_requires_contiguous             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_rejects_invalid_dim             |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_empty_reduction                 |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_special_norms                   |      1 |       0 |        1 |
| tests/test_weight_norm_differentiable_backward.py             | test_weight_norm_differentiable_backward_double_backward                 |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero                                                                |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_                                                               |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero_out                                                            |      1 |       0 |        1 |
| tests/test_zero.py                                            | test_zero__non_contiguous_view                                           |      1 |       0 |        1 |
| tests/test_rms_norm.py                                        | test_rms_norm_ascend_core_dim_boundary                                   |      0 |       1 |        1 |
| tests/test_rms_norm.py                                        | test_rms_norm_ascend_core_dim_capped                                     |      0 |       1 |        1 |
| tests/test_rms_norm.py                                        | test_rms_norm_ascend_small_shapes                                        |      0 |       1 |        1 |
| tests/test_rms_norm.py                                        | test_rms_norm_ascend_review_empty                                        |      0 |       1 |        1 |
| tests/test_rms_norm.py                                        | test_rms_norm_ascend_review_weight_gradient                              |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_train_ascend                                       |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_ascend                               |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_output_strides_ascend                              |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_output_strides_ascend                      |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_stream_advances_ascend               |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_high_seed_ascend                     |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend              |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                | test_rrelu_with_noise_inplace_train_multi_device_ascend                  |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_inplace_extrema_special_values                       |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_sum_contention                                       |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                              | test_scatter_reduce_amin_nan_layout                                      |      0 |       1 |        1 |
| tests/test_silu_backward.py                                   | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_softplus_backward.py                               | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_sparse_coo_tensor.py                               | test_sparse_coo_tensor_device_index                                      |      0 |       1 |        1 |
| TOTAL                                                         |                                                                          |    292 |      19 |      311 |
