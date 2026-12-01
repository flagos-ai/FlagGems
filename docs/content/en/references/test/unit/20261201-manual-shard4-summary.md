|                     filepath                     |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------ | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args                                    |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_invalid                            |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_dense_and_scalar                   |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_invalid_high_rank                  |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_values_nnz                         |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_singleton_uncoalesced_values       |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_strided_offset                     |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_error_across_tiles                 |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_index_dtype_message                |      1 |      0 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py    | test_validate_sparse_coo_tensor_args_dispatch                           |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                             | test_conv1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                             | test_conv1d_padding                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                             | test_conv1d_dilation                                                    |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                         | test_pin_memory                                                         |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                         | test_pin_memory_registered_on_composite_key                             |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                          | test_geometric_                                                         |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                          | test_geometric_various_p                                                |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                          | test_geometric                                                          |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_                                                    |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_default_params                                      |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_inplace_semantics                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_value_range                                         |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_batched_key                                         |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_stream_continuity                                   |      1 |      0 |       0 |        1 |
| tests/test__philox_uniform_.py                   | test_philox_uniform_large_offset                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                | test_nested_sum_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                | test_nested_sum_backward_edge                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_sum_backward.py                | test_nested_sum_backward_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                         | test_logaddexp2                                                         |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                         | test_logaddexp2_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_logaddexp2.py                         | test_logaddexp2_non_finite                                              |      1 |      0 |       0 |        1 |
| tests/test_quantized_gru.py                      | test_quantized_gru                                                      |      1 |      0 |       0 |        1 |
| tests/test_quantized_gru.py                      | test_quantized_gru_packed_data                                          |      1 |      0 |       0 |        1 |
| tests/test_histc.py                              | test_accuracy_histc                                                     |      1 |      0 |       0 |        1 |
| tests/test_histc.py                              | test_accuracy_histc_with_range                                          |      1 |      0 |       0 |        1 |
| tests/test_transform_bias_rescale_qkv.py         | test__transform_bias_rescale_qkv                                        |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward                                 |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_max_dim                         |      1 |      0 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_min_dim                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices                                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_bsr                                                   |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_batched                                               |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_int32_buffer                                          |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_alias_and_mutation                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_dispatch_stability                                    |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_dispatch_sentinel                                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices.py                       | test_crow_indices_unsupported_layout_raises                             |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims_                                                          |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__negative_dims                                            |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__scalar_and_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__aliasing                                                 |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__version_counter                                          |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__version_counter_identity                                 |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__invalid_dims                                             |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__expanded_overlap                                         |      1 |      0 |       0 |        1 |
| tests/test_swapdims_.py                          | test_swapdims__int_dtypes                                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d_backward.py          | test_reflection_pad3d_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr                                                           |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_result_is_independent_of_input_storage                    |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_resizes_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_writes_through_strided_buffer                         |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_reads_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_per_channel_quantization                                  |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_extreme_qparams                                           |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_storage_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_quantized_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_degenerate_shape                                          |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_degenerate_shape                                      |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_rejects_non_quantized_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_rejects_non_tensor_argument                               |      1 |      0 |       0 |        1 |
| tests/test_int_repr.py                           | test_int_repr_out_rejects_mismatched_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_any.py                                | test_any                                                                |      1 |      0 |       0 |        1 |
| tests/test_any.py                                | test_any_dims                                                           |      1 |      0 |       0 |        1 |
| tests/test_any.py                                | test_any_dim                                                            |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_csc                                     |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_csc_batched                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_bsc                                     |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_strided_ccol_1d                         |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_zero_columns                            |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_input_not_mutated                       |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_rejects_non_column_compressed           |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_coo_falls_through_to_native             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_dtype_of_index_storage                  |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_dispatch_stability                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_out_device_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_out_writes_and_returns_out              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_out_resizes                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_out_dtype_mismatch                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                  | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed       |      1 |      0 |       0 |        1 |
| tests/test_zero.py                               | test_zero                                                               |      1 |      0 |       0 |        1 |
| tests/test_zero.py                               | test_zero_                                                              |      1 |      0 |       0 |        1 |
| tests/test_zero.py                               | test_zero_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_zero.py                               | test_zero__non_contiguous_view                                          |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype            |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_optional_grads                       |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_end_to_end                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_reshaped_workspace                   |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_empty                                |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_special_values                       |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py      | test_thnn_fused_lstm_cell_backward_requires_no_grad                     |      1 |      0 |       0 |        1 |
| tests/test_set_.py                               | test_set_source_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_set_.py                               | test_set_source_tensor_storage_offset                                   |      1 |      0 |       0 |        1 |
| tests/test_set_.py                               | test_set_default                                                        |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                           | test__pad_enum_constant                                                 |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                           | test__pad_enum_reflect                                                  |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                           | test__pad_enum_replicate                                                |      1 |      0 |       0 |        1 |
| tests/test_pad_enum.py                           | test__pad_enum_circular                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean                                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_dim                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_multi_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_dim_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_edge                                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_empty_and_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_zero_sized_free_dimensions                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_real_input_complex_output                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_dtype_downcast                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_invalid_dims                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_out_resizes_and_returns_out                                |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_out_dtype_downcast                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_out_rejects_explicit_dtype_mismatch                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_out_rejects_device_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_complex_input                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_complex_and_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_backward_all_nan_slice                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_out_rejects_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_complex_input_real_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                            | test_nanmean_backward_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                              | test_asinh                                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                              | test_asinh_various_sizes                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                              | test_asinh_edge_cases                                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                              | test_asinh_empty_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                              | test_accuracy_asinh_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                              | test_asinh_                                                             |      1 |      0 |       0 |        1 |
| tests/test_diff.py                               | test_diff                                                               |      1 |      0 |       0 |        1 |
| tests/test_diff.py                               | test_diff_3d                                                            |      1 |      0 |       0 |        1 |
| tests/test_diff.py                               | test_diff_prepend_append                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                               | test_diff_second_order_rounding                                         |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__backward_other                                                 |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__backward_view                                                  |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__scalar_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__backward_rejects_leaf                                          |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__scalar_backward_rejects_leaf                                   |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__aliased_operand                                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__view_receiver                                                  |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__invalid_operand                                                |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                | test_ge__unsupported_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                       | test_is_same_size                                                       |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                       | test_is_same_size_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_is_same_size.py                       | test_is_same_size_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_logsumexp_backward_matches_aten_composite                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward_large_and_neg_inf                      |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp_backward_empty_reduction                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_logsumexp_backward_no_grad_input                                   |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_accuracy_logsumexp                                                 |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                          | test_logsumexp_backward_high_rank_and_duplicate_dims                    |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell                                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell_zero_sized                                       |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell_invalid_input                                    |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell_complex_rejected                                 |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell_autograd_graph                                   |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                           | test_accuracy_gru_cell_keyword_arguments                                |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                             | test_argmin                                                             |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py               | test_binary_cross_entropy                                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py               | test_binary_cross_entropy_weight                                        |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py               | test_binary_cross_entropy_out                                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy.py               | test_binary_cross_entropy_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put_                                                               |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__negative_index                                                |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__non_contiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__non_contiguous_narrow_accumulate                              |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__index_source_diff_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__integer                                                       |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__accumulate_duplicates                                         |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__dtypes                                                        |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__narrow_int_accumulate_wraparound                              |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__bool_accumulate_is_logical_or                                 |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__high_rank                                                     |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__empty_self_raises                                             |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__empty_index_is_noop                                           |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__index_out_of_range                                            |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__index_boundary_valid                                          |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__device_mismatch_raises                                        |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__index_dtype_and_numel_raise                                   |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__expanded_self_raises                                          |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__aliased_index_or_source_raises                                |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__interleaved_views_allowed                                     |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__disjoint_views_same_storage                                   |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__strided_source                                                |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__strided_index                                                 |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__transposed_index_and_source                                   |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__view_of_larger_storage                                        |      1 |      0 |       0 |        1 |
| tests/test_put_.py                               | test_put__complex32_rejected                                            |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                   | test_diagonal_scatter                                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                   | test_diagonal_scatter_offset                                            |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                   | test_diagonal_scatter_negative_offset                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                   | test_diagonal_scatter_non_last_dims                                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                   | test_diagonal_scatter_large_offset                                      |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter.py                   | test_diagonal_scatter_non_square                                        |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py             | test_batch_norm_with_update                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py             | test_batch_norm_with_update_non_contiguous_params                       |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py             | test_batch_norm_with_update_requires_running_stats                      |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py             | test_batch_norm_with_update_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py             | test_batch_norm_with_update_param_size_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update.py             | test_batch_norm_with_update_empty_dims                                  |      1 |      0 |       0 |        1 |
| tests/test_less_.py                              | test_less_                                                              |      1 |      0 |       0 |        1 |
| tests/test_less_.py                              | test_less_scalar_                                                       |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                            | test_sigmoid                                                            |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                            | test_sigmoid_                                                           |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                            | test_sigmoid_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized                                             |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized_memory_format                               |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized_device_default_cpu                          |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized_out_matches_reference                       |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized_requires_quantized_dtype                    |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized_rejects_string_memory_format                |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py             | test_empty_affine_quantized_registered_in_full_config                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                            | test_deg2rad                                                            |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                            | test_deg2rad_                                                           |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                            | test_deg2rad_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                            | test_deg2rad_out_byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                               | test_log_                                                               |      1 |      0 |       0 |        1 |
| tests/test_log_.py                               | test_log_large_inplace                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_.py                               | test_log_special_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_log_.py                               | test_log_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_.py                               | test_log_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_.py                               | test_log_unsupported_dtype_raises                                       |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                            | test_rad2deg                                                            |      1 |      0 |       0 |        1 |
| tests/test_rad2deg.py                            | test_rad2deg_                                                           |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py     | test_jagged_to_padded_dense_forward                                     |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py     | test_jagged_to_padded_dense_forward_padding                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py   | test_new_zeros_with_same_feature_meta                                   |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py   | test_new_zeros_with_same_feature_meta_invalid_batch_dims                |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse                                                           |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_rcond                                                     |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_batch_above_cuda_grid_y_limit                             |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_rcond_and_rank_deficiency                                 |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_nonfinite                                                 |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_invalid_input                                             |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_large_multitile_and_moore_penrose                         |      1 |      0 |       0 |        1 |
| tests/test_pinverse.py                           | test_pinverse_non_diagonal_difficult_inputs                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py          | test_rrelu_with_noise_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_accuracy_fill_diagonal_                                            |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_accuracy_fill_diagonal__wrap                                       |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_accuracy_fill_diagonal__noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_fill_diagonal__wrap_rejects_out_of_bounds_strided_view             |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_accuracy_fill_diagonal__non_float                                  |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_fill_diagonal__rejects_tensors_with_fewer_than_two_dims            |      1 |      0 |       0 |        1 |
| tests/test_fill_diagonal_.py                     | test_fill_diagonal__rejects_unequal_higher_dimensions                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__identity                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__sparse_dims_grow                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__hybrid_sparse_dims_grow                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__dense_dims_grow                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__dense_dims_grow_complex                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__empty_reinterpret                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__non_empty_rejects                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_resize_.py                     | test_sparse_resize__rejects_non_coo                                     |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                     | test_take_along_dim                                                     |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                     | test_take_along_dim_dtypes                                              |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                     | test_take_along_dim_none                                                |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                     | test_take_along_dim_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_take_along_dim.py                     | test_take_along_dim_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors                                            |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_metadata                                   |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_strided_flat                               |      1 |      0 |       0 |        1 |
| tests/test_unflatten_dense_tensors.py            | test_unflatten_dense_tensors_exceeds_flat                               |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa                                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_uint8_and_layout                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_transposed_input                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_out                                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_vec                                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_vec_requires_one_size                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py           | test_sparse_broadcast_to_copy_identity                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py           | test_sparse_broadcast_to_copy_prepend                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py           | test_sparse_broadcast_to_copy_expand_sparse_dim                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py           | test_sparse_broadcast_to_copy_uncoalesced                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py           | test_sparse_broadcast_to_copy_materialises_fresh_storage                |      1 |      0 |       0 |        1 |
| tests/test_sparse_broadcast_to_copy.py           | test_sparse_broadcast_to_copy_out                                       |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                             | test_repeat                                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_accuracy_nested_tensor_storage_offsets                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_from_shared_buffer_views             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_stored_offsets_with_gap              |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_empty_nested                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_scalar_nesting                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_cpu_nested                           |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_aliases_native_metadata              |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_non_nested_error                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_storage_offsets.py      | test_nested_tensor_storage_offsets_dispatch_stability                   |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                | test_lt_                                                                |      1 |      0 |       0 |        1 |
| tests/test_lt_.py                                | test_lt_scalar_                                                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                | test_accuracy_adaptive_avg_pool2d_forward                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                | test_accuracy_adaptive_avg_pool2d_boundary_layout                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                | test_accuracy_adaptive_avg_pool2d_out                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                | test_accuracy_adaptive_avg_pool2d_out_layout                            |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                | test_accuracy_adaptive_avg_pool2d_out_resizes                           |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                               | test_ixor                                                               |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                               | test_ixor_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                               | test_ceil                                                               |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                               | test_ceil_                                                              |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                               | test_ceil_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                          | test_full_like                                                          |      1 |      0 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py    | test_upsample_bilinear2d_aa_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py         | test_special_modified_bessel_k1                                         |      1 |      0 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py         | test_special_modified_bessel_k1_out                                     |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                           | test_rnn_relu                                                           |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                           | test_rnn_relu_direct_wrapper                                            |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                           | test_rnn_relu_direct_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_rnn_relu.py                           | test_rnn_relu_large_hidden                                              |      1 |      0 |       0 |        1 |
| tests/test_dropout.py                            | test_dropout                                                            |      1 |      0 |       0 |        1 |
| tests/test_dropout.py                            | test_native_dropout_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                    | test_cross_attention_matches_reference                                  |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                    | test_cross_attention_mask_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                    | test_fully_masked_rows_are_exact_zero                                   |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                    | test_noncontiguous_qkv_and_mask                                         |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                    | test_cross_attention_validation_contract                                |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                    | test_head_dimension_upper_bound                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                              | test_atan2                                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                              | test_atan2_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2.py                              | test_atan2_out_integer_rejects                                          |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                            | test_erfinv                                                             |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                            | test_erfinv_                                                            |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                            | test_missing_lgamma_uses_fallback                                       |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                            | test_fallback_lgamma                                                    |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                            | test_lgamma                                                             |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                            | test_lgamma_                                                            |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                            | test_lgamma_byte_                                                       |      1 |      0 |       0 |        1 |
| tests/test_divide.py                             | test_divide                                                             |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                 | test__ctc_loss_backward_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                 | test__ctc_loss_backward_zero_infinity                                   |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                 | test__ctc_loss_backward_tensor_overload                                 |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                 | test__ctc_loss_backward_out                                             |      1 |      0 |       0 |        1 |
| tests/test__ctc_loss_backward.py                 | test__ctc_loss_backward_out_resize                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                   | test_reflection_pad1d                                                   |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                   | test_reflection_pad1d_out                                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_basic                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_with_range                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_density                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                        | test_histogramdd_degenerate_range                                       |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo                                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_flags                              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_empty                              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_strided_inputs                     |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_out                                |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_zero_dim                   |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch             |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_positional_flags           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type          |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py    | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch         |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py            | test_large_foreach_reduction_on_device                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py     | test_nested_tensor_from_tensor_list                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py     | test_dispatch_reaches_gems_impl                                         |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                          | test_hardswish_                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                          | test_hardswish                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                          | test_hardswish_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                          | test_hardswish_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py               | test_thnn_fused_lstm_cell                                               |      1 |      0 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py               | test_thnn_fused_lstm_cell_with_bias                                     |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                         | test_ior_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_w8a8_block_fp8_matmul.py              | test_w8a8_block_fp8_matmul                                              |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min                                                                |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward_ties                                                  |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward_nan_forward_gap                                       |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward_dim_ties                                              |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward_dim_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_min.py                                | test_min_backward_grid_stride_and_large_grid_limit                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                  | test_scaled_grouped_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                  | test_scaled_grouped_mm_fp8_core                                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                  | test_scaled_grouped_mm_fp8_encodings                                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                  | test_scaled_grouped_mm_scale_before_output_cast                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                  | test_scaled_grouped_mm_reduction_addressing                             |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_accuracy                                                      |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_broadcast                                                     |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_non_contiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_negative_p                                                    |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_fp64                                                          |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_dist.py                               | test_dist_empty_raises                                                  |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_                                                     |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_default_params                                       |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_mean_std                                             |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_inplace_semantics                                    |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_batched_key                                          |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_stream_continuity                                    |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_large_offset                                         |      1 |      0 |       0 |        1 |
| tests/test_philox_normal_.py                     | test_philox_normal_statistics                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_out_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_dtype_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                           | test_lu_solve_pivots_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod                                                     |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_int_bool                                            |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_sequence_form                                       |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_row_order                                           |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_nan_inf                                             |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_rejects_empty_list                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_rejects_multidim_input                              |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_rejects_mixed_device                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_rejects_mixed_dtype                                 |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_rejects_non_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                     | test_cartesian_prod_backward_mixed_requires_grad                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py      | test_embedding_bag_sparse_backward_sum                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py      | test_embedding_bag_sparse_backward_mean                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py      | test_embedding_bag_sparse_backward_per_sample_weights                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_sparse_backward.py      | test_embedding_bag_sparse_backward_padding_idx                          |      1 |      0 |       0 |        1 |
| tests/test_var.py                                | test_accuracy_var                                                       |      1 |      0 |       0 |        1 |
| tests/test_var.py                                | test_accuracy_var_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_var.py                                | test_accuracy_var_correction                                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe_dtype                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsr_tensor_unsafe.py           | test_sparse_bsr_tensor_unsafe_skips_index_validation                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel                                               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_last_axis                                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_tie_cases                                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_round_trip                                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_float_zero_points                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_float_zero_points_tie_cases                   |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_float_zero_points_qscheme_differs             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_out                                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_out_matches_aten_out                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_out_rejects_wrong_dtype                       |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_out_noncontiguous                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_non_float_input                       |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_float_zero_point_non_float_input      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_bad_axis                              |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_cpu_qparams                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_multi_dim_qparams                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_short_qparams                         |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_integer_scales                        |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_unsupported_dtype                     |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_rejects_out_of_range_zero_point               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_zero_point_error_matches_native               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_channel.py               | test_quantize_per_channel_accepts_valid_zero_points                     |      1 |      0 |       0 |        1 |
| tests/test_masked_select.py                      | test_masked_select                                                      |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                              | test_addmv                                                              |      1 |      0 |       0 |        1 |
| tests/test_addmv.py                              | test_addmv_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                    | test_linear_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                    | test_linear_backward_grad_input_only                                    |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                    | test_linear_backward_grad_weight_only                                   |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                    | test_linear_backward_grad_bias_only                                     |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                            | test_glu_jvp                                                            |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                            | test_glu_jvp_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py             | test_copy_sparse_to_sparse_                                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py             | test_copy_sparse_to_sparse_self_alias                                   |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py             | test_copy_sparse_to_sparse_dtype_conversion                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py             | test_copy_sparse_to_sparse_nonempty_shrink_raises                       |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py             | test_copy_sparse_to_sparse_nonempty_grow                                |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                 | test_cross_entropy_loss_indices                                         |      1 |      0 |       0 |        1 |
| tests/test_cross_entropy_loss.py                 | test_cross_entropy_loss_probabilities                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py               | test_sparse_sampled_addmm                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py               | test_sparse_sampled_addmm_large                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py               | test_sparse_sampled_addmm_out                                           |      1 |      0 |       0 |        1 |
| tests/test_resize.py                             | test_resize                                                             |      1 |      0 |       0 |        1 |
| tests/test_resize.py                             | test_resize_                                                            |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_scalar_out                                             |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_dim_none_keepdim_shape                                 |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_maximum_reduction_one_valid                            |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_large_q_is_tiled                                       |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_gather_interpolations                                  |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_noncontiguous_out                                      |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_all_nan_and_path_boundaries                            |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_special_values_and_scalar_tensor_q                     |      1 |      0 |       0 |        1 |
| tests/test_nanquantile.py                        | test_nanquantile_errors                                                 |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                         | test_native_group_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                         | test_group_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                         | test_group_norm_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_lcm_.py                               | test_lcm_                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                | test_exp                                                                |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                | test_exp_                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                | test_exp_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_geometric.py                          | test_geometric_backend_distribution                                     |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                          | test_geometric__backend_distribution                                    |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                          | test_geometric_backend_layout_and_generator                             |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                          | test_geometric__backend_layout_and_generator                            |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                          | test_geometric_backend_invalid_p                                        |      0 |      0 |       1 |        1 |
| tests/test_geometric.py                          | test_geometric__backend_invalid_p                                       |      0 |      0 |       1 |        1 |
| tests/test_act_quant.py                          | test_act_quant_triton                                                   |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_slow_path_bounds                                              |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_fast_path_tail                                                |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_strided_input                                                 |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_empty_boundaries                                              |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_zero_order_copy                                               |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_large_second_order                                            |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_graph_replay                                                  |      0 |      0 |       1 |        1 |
| tests/test_diff.py                               | test_diff_launch_boundaries                                             |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                    | test_dense_transpose_detection_matches_torch                            |      0 |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                    | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs |      0 |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py              | test_upsample_lanczos2d_aa_dispatch                                     |      0 |      0 |       1 |        1 |
| tests/test_min.py                                | test_min_all_inf                                                        |      0 |      0 |       1 |        1 |
| tests/test_min.py                                | test_min_dim                                                            |      0 |      0 |       1 |        1 |
| tests/test_euclidean_dist.py                     | test_euclidean_dist                                                     |      0 |      1 |       0 |        1 |
| TOTAL                                            |                                                                         |    501 |      1 |      20 |      522 |
|                       filepath                       |                                  function                                   | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | --------------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/core/test_external_baseline.py                 | test_nested_metadata_matches_even_when_shape_key_is_a_descriptor            |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_tensor_identity_mismatch_does_not_use_first_shape_shortcut             |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_scalar_type_and_value_mismatches_fall_back                             |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_ambiguity_does_not_select_first_record                                 |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_named_inputs_require_binding_and_compare_scalars                       |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_legacy_shape_and_microsecond_units_and_private_operator_names          |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_invalid_latency_is_a_miss                                              |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_invalid_file_warns_and_disables_comparison                             |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_missing_file_warns_and_valid_metadata_is_preserved                     |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_scaling_selects_chip_and_resource_and_prefers_measured                 |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_invalid_scaling_falls_back_to_raw_ratio                                |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_external_ratio_preserves_native_measurements_and_records_provenance    |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_skip_native_can_use_external_data_and_a_miss_keeps_na                  |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_real_summary_prefers_external_per_case_and_preserves_fallback          |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_malformed_metadata_does_not_fall_through_to_legacy_shape               |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_malformed_resource_and_oversized_latency_do_not_break_benchmarks       |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_factory_device_matches_selected_backend_without_weakening_other_inputs |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_thead_runtime_vendor_uses_ops_baseline_t_head_scaling                  |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_h200_does_not_use_h20_scaling                                          |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_device_normalization_requires_the_selected_target                      |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_factory_normalization_still_checks_all_other_parameters                |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_named_device_metadata_uses_the_same_target_rule                        |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_overlapping_models_select_the_exact_chip_and_preserve_suffixes         |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_vendor_alias_is_explicit_and_does_not_match_other_vendors              |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_malformed_kwargs_metadata_falls_back_without_crashing                  |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_legacy_shape_cannot_establish_multi_input_or_parameter_abi             |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_legacy_sglang_packed_silu_and_mul_does_not_match_two_tensor_gems_abi   |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_incomplete_named_metadata_cannot_choose_a_semantic_baseline            |      1 |       0 |        1 |
| tests/core/test_external_baseline.py                 | test_complete_named_metadata_still_matches_and_checks_all_parameters        |      1 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py      | test_batch_norm_with_update_functional                                      |      1 |       0 |        1 |
| tests/test_matrix_exp_backward.py                    | test_matrix_exp_backward                                                    |      1 |       0 |        1 |
| tests/test_resize_output.py                          | test_resize_output                                                          |      1 |       0 |        1 |
| tests/test_trace.py                                  | test_trace                                                                  |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor                                      |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_float_zero_points                    |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_noncontiguous                        |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_empty                                |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_float_input                          |      1 |       0 |        1 |
| tests/test_make_per_channel_quantized_tensor.py      | test_make_per_channel_quantized_tensor_unsupported_dtype                    |      1 |       0 |        1 |
| tests/test_addmm_.py                                 | test_addmm_                                                                 |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy                                                  |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_noncontiguous_input                              |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_broadcast_input                                  |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_storage_offset                                   |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_independent_storage                              |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_zero_dim                                         |      1 |       0 |        1 |
| tests/test_reshape_copy.py                           | test_accuracy_reshape_copy_size_mismatch                                    |      1 |       0 |        1 |
| tests/test_pad_packed_sequence.py                    | test_pad_packed_sequence                                                    |      1 |       0 |        1 |
| tests/test_pad_packed_sequence.py                    | test_pad_packed_sequence_padding                                            |      1 |       0 |        1 |
| tests/test_fliplr.py                                 | test_accuracy_fliplr                                                        |      1 |       0 |        1 |
| tests/test_fliplr.py                                 | test_accuracy_fliplr_non_float                                              |      1 |       0 |        1 |
| tests/test_fliplr.py                                 | test_accuracy_fliplr_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_fliplr.py                                 | test_fliplr_rejects_inputs_with_fewer_than_two_dims                         |      1 |       0 |        1 |
| tests/test_logaddexp.py                              | test_logaddexp                                                              |      1 |       0 |        1 |
| tests/test_logaddexp.py                              | test_logaddexp_out                                                          |      1 |       0 |        1 |
| tests/test_masked_softmax_backward.py                | test_masked_softmax_backward                                                |      1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                       | test_mkldnn_rnn_layer                                                       |      1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                       | test_mkldnn_rnn_layer_direct_wrapper                                        |      1 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                       | test_mkldnn_rnn_layer_direct_backward                                       |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky                                                               |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_upper                                                         |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_batch                                                         |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_non_contiguous                                                |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_non_contiguous_batch                                          |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_batched_4d                                                    |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_not_positive_definite_raises                                  |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_empty_batch                                                   |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_non_square_raises                                             |      1 |       0 |        1 |
| tests/test_cholesky.py                               | test_cholesky_large_n_fallback                                              |      1 |       0 |        1 |
| tests/test_fw_primal_copy.py                         | test_fw_primal_copy                                                         |      1 |       0 |        1 |
| tests/test_fw_primal_copy.py                         | test_fw_primal_copy_int                                                     |      1 |       0 |        1 |
| tests/test_fw_primal_copy.py                         | test_fw_primal_copy_noncontiguous                                           |      1 |       0 |        1 |
| tests/test_fw_primal_copy.py                         | test_fw_primal_copy_out                                                     |      1 |       0 |        1 |
| tests/test_fw_primal_copy.py                         | test_fw_primal_copy_high_rank                                               |      1 |       0 |        1 |
| tests/test_fw_primal_copy.py                         | test_fw_primal_copy_out_high_rank                                           |      1 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                       | test_rwkv_mmsparsity                                                        |      1 |       0 |        1 |
| tests/test_special_round.py                          | test_special_round                                                          |      1 |       0 |        1 |
| tests/test_special_round.py                          | test_special_round_out                                                      |      1 |       0 |        1 |
| tests/test_special_round.py                          | test_special_round_midpoints                                                |      1 |       0 |        1 |
| tests/test_special_round.py                          | test_special_round_decimals                                                 |      1 |       0 |        1 |
| tests/test_special_round.py                          | test_special_round_out_decimals                                             |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh                                                                   |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_                                                                  |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_backward                                                          |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward                                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward_with_scales                          |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                | test_nested_view_from_jagged_basic                                          |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                | test_nested_view_from_jagged_batch_sizes                                    |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                | test_nested_view_from_jagged_with_lengths                                   |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                | test_nested_view_from_jagged_minmax_seqlen                                  |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                | test_nested_view_from_jagged_ragged_idx                                     |      1 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                | test_nested_view_from_jagged_int32_offsets                                  |      1 |       0 |        1 |
| tests/test_heaviside.py                              | test_heaviside_tensor                                                       |      1 |       0 |        1 |
| tests/test_heaviside.py                              | test_heaviside_out                                                          |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_single_diagonal                                                |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_multiple_diagonals                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_various_offsets                                                |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_non_square                                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_empty                                                          |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_layouts                                                        |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_1d_scalar_promotion                                            |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_offsets_dtype                                                  |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_duplicate_offsets                                              |      1 |       0 |        1 |
| tests/test_skip_layer_norm.py                        | test_skip_layernorm                                                         |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py | test_thnn_differentiable_gru_cell_backward                                  |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py | test_thnn_differentiable_gru_cell_backward_noncontiguous                    |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py | test_thnn_differentiable_gru_cell_backward_empty                            |      1 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py | test_thnn_differentiable_gru_cell_backward_invalid_shape                    |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril                                                                   |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_noncontiguous                                                     |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_wide_exact_row_dispatch                                           |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_tiny_batched_tile_dispatch                                        |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_tiny_batched_tile_correctness                                     |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out                                                               |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out_resizes                                                       |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out_aliases_input                                                 |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out_noncontiguous_out                                             |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out_sliced_leading_batch_out                                      |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out_extreme_diagonal_noncontiguous_out                            |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_out_strided_dispatch_guards                                       |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace                                                           |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_noncontiguous                                             |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_strided_batched_view                                      |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_expanded_view                                             |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_overlapping_as_strided_view                               |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_empty                                                             |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_empty                                                     |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_extreme_diagonal                                          |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_invalid_rank                                                      |      1 |       0 |        1 |
| tests/test_tril.py                                   | test_tril_inplace_invalid_rank                                              |      1 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py         | test_batch_norm_impl_index_backward_train                                   |      1 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py         | test_batch_norm_impl_index_backward_eval                                    |      1 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py         | test_batch_norm_impl_index_backward_empty                                   |      1 |       0 |        1 |
| tests/test_clamp.py                                  | test_clamp                                                                  |      1 |       0 |        1 |
| tests/test_clamp.py                                  | test_clamp_                                                                 |      1 |       0 |        1 |
| tests/test_vstack.py                                 | test_accuracy_vstack                                                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                  | test_upsample_bicubic2d_aa                                                  |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                  | test_upsample_bicubic2d_aa_backward                                         |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths                                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets                                                 |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths                                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths_out                                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets_out                                             |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths_out                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets_out                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets                                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_indices_unsupported                                     |      1 |       0 |        1 |
| tests/test_mv.py                                     | test_mv                                                                     |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_stable_state_skips_mode_resolution_and_device_changes_recheck          |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_expired_auto_failure_invalidates_dispatch_even_after_idle              |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_environment_changes_recheck_and_removal_restores_state                 |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_changed_mode_clears_compiled_entries                                   |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_failed_resolution_is_not_cached                                        |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_api_include_state_and_registry_changes_invalidate                      |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_live_mode_switches_preserve_default_cost_and_expanded                  |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_invalid_live_setting_raises_until_fixed                                |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_explicit_default_ignores_irrelevant_model_and_include_changes          |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_model_source_is_not_a_mode_selection_dependency                        |      1 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py          | test_auto_fuse_invalidates_all_entries_for_the_same_model                   |      1 |       0 |        1 |
| tests/test_linalg_lu_solve.py                        | test_linalg_lu_solve                                                        |      1 |       0 |        1 |
| tests/test_linalg_lu_solve.py                        | test_linalg_lu_solve_batched                                                |      1 |       0 |        1 |
| tests/test_isposinf.py                               | test_isposinf                                                               |      1 |       0 |        1 |
| tests/test_index_copy_.py                            | test_index_copy                                                             |      1 |       0 |        1 |
| tests/test_index_copy_.py                            | test_index_copy_                                                            |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                 | test_flash_attn_varlen_func                                                 |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                 | test_flash_attn_varlen_func_noncontiguous_kv_cache                          |      1 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                 | test_flash_attn_varlen_func_swap_qg                                         |      1 |       0 |        1 |
| tests/test_eq_.py                                    | test_eq_                                                                    |      1 |       0 |        1 |
| tests/test_eq_.py                                    | test_eq_scalar_                                                             |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell                                           |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell_noncontiguous                             |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell_empty                                     |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell_hidden_bias_without_input_bias            |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell_rejects_input_bias_only                   |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_thnn_fused_gru_cell_rejects_unsupported_dtype                          |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell_out                                       |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_accuracy_thnn_fused_gru_cell_out_resize                                |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_thnn_fused_gru_cell_out_aliases_input                                  |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_thnn_fused_gru_cell_out_rejects_invalid_dtype                          |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_thnn_fused_gru_cell_out_rejects_invalid_device                         |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_thnn_fused_gru_cell_out_rejects_overlapping_outputs                    |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell.py                    | test_thnn_fused_gru_cell_backward_end_to_end                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor                                                    |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out                                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_half_way_values                                    |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_non_contiguous                                     |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_rejects_non_float32                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_empty                                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_dtype_mismatch                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_shape_mismatch                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_memory_format                                      |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_public_entry_keeps_layout                          |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_zero_point_range                                   |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_contiguous_unchanged                               |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_matches_native_layout                          |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_preserves_offset_and_strides                   |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_mismatched_qparams                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_rejects_per_channel_out                        |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_aliasing_input                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_uses_triton_not_native_copy                    |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_rejects_internally_overlapping_out             |      1 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py              | test_cudnn_batch_norm_backward_fp64_split                                   |      1 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                    | test_accuracy_adaptive_avg_pool1d_forward                                   |      1 |       0 |        1 |
| tests/test_isclose.py                                | test_isclose                                                                |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward                                           |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_noncontiguous                             |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_empty                                     |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_invalid_workspace                         |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_out                                       |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_out_resize                                |      1 |       0 |        1 |
| tests/test_fmod_.py                                  | test_fmod_                                                                  |      1 |       0 |        1 |
| tests/test_cast_Long.py                              | test_cast_Long                                                              |      1 |       0 |        1 |
| tests/test_cast_Long.py                              | test_cast_Long_strided                                                      |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                     | test_backward                                                               |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                     | test_dispatch_and_compute                                                   |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                     | test_saved_hooks_and_fresh_data                                             |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                     | test_nondefault_stream                                                      |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                     | test_overload_tie_gradient                                                  |      1 |       0 |        1 |
| tests/test_nanmedian_backward.py                     | test_global_nanmedian_special_values                                        |      1 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py      | test_batch_norm_with_update_functional_no_running_stats                     |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_training_cli_requires_config_and_variant                               |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_training_cli_rejects_unsafe_variant                                    |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_training_cli_rejects_negative_progress_interval                        |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_status_and_disabled_progress_have_explicit_output_contract             |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_training_rejects_same_platform_with_different_architectures            |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_training_exports_platform_identity_and_retained_architecture           |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_routed_training_separates_model_dtype_groups                           |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_routed_training_excludes_unsupported_rows                              |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_routed_training_does_not_export_empty_or_failed_collection             |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_collection_rows_are_flattened_to_streaming_training_jsonl              |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_mul_collection_rows_reuse_derived_variant_inputs                       |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_collection_failure_uses_workload_not_model_input_dimensions            |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_collection_failure_reports_missing_workload_dimensions                 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_generic_config_timing_serialization_uses_triton_quantile_order         |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_generic_config_progress_interval_handles_environment_values            |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_worker_log_forwarding_buffers_partial_lines                            |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                | test_worker_environment_contains_device_and_database_overrides              |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py              | test_cudnn_batch_norm_backward                                              |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                    | test_rms_norm_w8a16_int8                                                    |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_int8.py                    | test_rms_norm_w8a16_int8_ragged_shapes                                      |      0 |       1 |        1 |
| TOTAL                                                |                                                                             |    219 |      21 |      240 |
