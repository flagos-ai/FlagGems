|                         filepath                         |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| -------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate_benchmark.py            | test_reference_is_timed_on_both_sides                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_missing_reference_is_an_error                                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_custom_execution_must_explicitly_support_contract                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_candidate_timer_cannot_be_omitted                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate_benchmark.py            | test_timer_must_actually_invoke_reference                                |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                          | test_addmm_activation                                                    |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                          | test_addmm_activation_out                                                |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                | test__pin_memory                                                         |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                | test__pin_memory_registered_on_cpu_key                                   |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                               | test_underscore_weight_norm                                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                        | test_accuracy_adaptive_avg_pool1d_forward                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py               | test_adaptive_max_pool3d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                   | test_addcdiv_                                                            |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_real_dtypes                                                 |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_0d                                                          |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_1d_matches_native_error                                     |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_mutation_through_view                                       |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_matches_native_view_table                                   |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_diagnostics_parity                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_accuracy_aminmax_no_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax                                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_zero                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_inf                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_int                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_nan                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_out_resizes_and_aliases                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_out_rejects_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_empty_matches_aten                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_coordinate_view                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_no_dim_strided                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_strided_nan                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_empty_axis                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_wide_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_strided_out                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_sampled_rows                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_out_alias                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_out_contract                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_negative_output                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_validate_both_outputs_before_write                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_inference_output_guard                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_shared_output_version                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_private_output_version                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_grid_stride                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_column_tail                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_overlapping_tail                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_odd_row_pairs                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_same_out                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_ascend_legacy_double_nan                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_ties                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_zero_ties_in_tail                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_selective_gradient                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_negative_views                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_rounded_ties                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_noncontiguous_and_nan                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_single_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                               | test_arange                                                              |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                               | test_arange_start_dtype_inference                                        |      1 |      0 |       0 |        1 |
| tests/test_arange_start.py                               | test_arange_start_float_args_follow_default_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_argmax.py                                     | test_argmax                                                              |      1 |      0 |       0 |        1 |
| tests/test_argmax.py                                     | test_argmax_non_inner_padding                                            |      1 |      0 |       0 |        1 |
| tests/test_argmax.py                                     | test_argmax_non_power_of_2_non_inner                                     |      1 |      0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                     | test_ascend_core_count_is_cached_per_tensor_device                       |      1 |      0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                     | test_ascend_core_count_uses_runtime_for_an_unindexed_device              |      1 |      0 |       0 |        1 |
| tests/test_ascend_runtime_queries.py                     | test_ascend_core_count_keeps_the_callers_fallback                        |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                 | test_atleast_1d                                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_1d.py                                 | test_atleast_1d_nan_inf                                                  |      1 |      0 |       0 |        1 |
| tests/test_bartlett_window.py                            | test_bartlett_window                                                     |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py          | test_batch_norm_with_update_functional                                   |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py              | test_binary_cross_entropy_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py              | test_binary_cross_entropy_backward_weighted                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                | test_bitwise_not                                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                | test_bitwise_not_                                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                         | test_bitwise_xor_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                         | test_bitwise_xor_tensor_extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                         | test_bitwise_xor_tensor_                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                         | test_bitwise_xor_tensor__extremes                                        |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char_strided                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char_fractional                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char_requires_grad                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char_integer_limits                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char_negative_view                                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_csc                                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_csc_batched                              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_bsc                                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_strided_ccol_1d                          |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_strided_ccol_multi_dim                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_zero_columns                             |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_input_not_mutated                        |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_rejects_non_column_compressed            |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_coo_falls_through_to_native              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_dtype_of_index_storage                   |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_dispatch_stability                       |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_out_device_mismatch                      |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_out_writes_and_returns_out               |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_out_resizes                              |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_out_dtype_mismatch                       |      1 |      0 |       0 |        1 |
| tests/test_ccol_indices_copy.py                          | test_accuracy_ccol_indices_copy_out_rejects_non_column_compressed        |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle.py                            | test_channel_shuffle                                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                         | test_clamp_min_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                         | test_clamp_min_backward_expanded_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                         | test_clamp_min_backward_noncontiguous_input                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                         | test_clamp_min_backward_nan_and_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_min_backward.py                         | test_clamp_min_backward_rounded_bound                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_csr                                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_bsr                                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_mutation_through_view                          |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_unsupported_layouts                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_dispatch_sentinel                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_int32_indices                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_batched                                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices.py                                | test_accuracy_col_indices_empty_csr                                      |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                  | test_conv_depthwise2d_backward_fp32                                      |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                  | test_conv_depthwise2d_backward_half                                      |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d_backward.py                  | test_conv_depthwise2d_backward_non_contiguous                            |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo                                     |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_flags                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_empty                               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_strided_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_out                                 |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_zero_dim                    |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_rank_mismatch               |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_batch_mismatch              |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_unsupported_dtype           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_positional_flags            |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_invalid_flag_type           |      1 |      0 |       0 |        1 |
| tests/test_convert_indices_from_csr_to_coo.py            | test_convert_indices_from_csr_to_coo_rejects_out_dtype_mismatch          |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                      | test_cosine_embedding_loss                                               |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                      | test_cosine_embedding_loss_small_norm                                    |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_posdim                                                |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_posdim_with_nan                                       |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_posdim_bool                                           |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_negdim                                                |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_negdim_with_nan                                       |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_negdim_bool                                           |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                              | test_cummax_helper_dim0                                                  |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad                                                             |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_                                                            |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_out_byte                                                    |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad__value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_out_value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_params                                                      |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_out_params                                                  |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_int                                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_low_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_single_element                                        |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_params                                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_ascend_strided_copy                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_ascend_storage_word_views                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                              | test_diagonal_copy_ascend_grid_stride                                    |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                       | test_accuracy_dimV_coo                                                   |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                       | test_accuracy_dimV_matches_indices_formula                               |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                       | test_accuracy_dimV_unsupported_layouts_raise                             |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                       | test_accuracy_dimV_dispatch_stability                                    |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                   | test_dropout_                                                            |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                   | test_dropout__noop                                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                  | test_embedding                                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                  | test_embedding_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_matches_reference                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_long_bags                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_invalid_indices                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_fp32_coefficients                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_direct_table_operand                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_column_major_grad_output                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_noncontiguous_inputs                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                       | test_embedding_spmdm_grad_validation                                     |      1 |      0 |       0 |        1 |
| tests/test_euclidean_dist.py                             | test_euclidean_dist                                                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_grad_factor              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_low_dtype                                 |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_noncontiguous_and_special_values          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_alternating_views                         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_low_dtype                                 |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_dynamic_layout                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_special_values                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_double_input                              |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_unaligned_tail                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_complex                                   |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_negative_view                             |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_low_dtype                                 |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_dynamic_layout                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_real_special_values                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_wide_exponent                             |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_negative_view                             |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_double_endpoints                          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out                                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out_low_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_out                                       |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_scalar_out_low_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_out_low_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_tensor_tensor_out_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_out_rejects_non_double_output                           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_tensor_scalar_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_scalar_tensor_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_out_storage_and_errors                                  |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                | test_float_power_out_inference_mode                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_copy_.py                              | test_foreach_copy_compiled_read_after_write                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_copy_.py                              | test_foreach_copy_compiled_return_contract                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                 | test_fused_adam                                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                 | test_fused_adam_                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                 | test_fused_adam_amsgrad_history                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                 | test_fused_adam_grad_scale                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                 | test_fused_adam_preserves_inputs_with_grad_scale                         |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward                             |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_per_channel                 |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_fq_switch                   |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_mask_parts                  |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_mask_extremes               |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_symmetric                   |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_non_contiguous              |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_empty                       |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_0d                          |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_boundary                    |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_mismatched_qparams_rejected |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_int_rejected                |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_updated_qparams             |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_reciprocal_mul_regression   |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu                                                                |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_ascend_config                                                  |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_tile_boundaries                                                |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_finite_edge_accuracy                                           |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_layout_and_storage                                             |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_public_api_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_forward_backward_against_autograd                              |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                       | test_gelu_more_than_65535_tiles                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward_ascend_boundaries                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward_ascend_output_mask                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward_ascend_empty                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward_shared_storage                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward_grid_stride                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward_interleaved_channels                       |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor_                                                          |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__float_range                                              |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__int_range                                                |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__small_shapes_float                                       |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__same_value_extremes                                      |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                 | test_gt_tensor__ascend_large_grid                                        |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                   | test_hardtanh                                                            |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                   | test_hardtanh_explicit                                                   |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                   | test_hardtanh_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                   | test_hardtanh_out_explicit                                               |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                   | test_hardtanh_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                   | test_hardtanh_out_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                      | test_accuracy_histc                                                      |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                      | test_accuracy_histc_with_range                                           |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                                    | test_igamma_                                                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_contiguous_suffix                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_unique_contiguous_gather                                  |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_                                                          |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_inplace_contiguous_suffix                                 |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_invalid_index                                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_empty_index                                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_repeated_indices                                          |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_graph_replay                                              |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_short_invalid_preserves_input                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_multiblock_bounds                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                  | test_index_add_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out_noncontiguous_out                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_noncoo_layout_raises_not_implemented                  |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                 | test_ior_tensor                                                          |      1 |      0 |       0 |        1 |
| tests/test_isinf.py                                      | test_isinf                                                               |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                     | test_kl_div                                                              |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                     | test_kl_div_zero_target                                                  |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                     | test_kl_div_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_kl_div.py                                     | test_kl_div_functional                                                   |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                       | test_leaky_relu_backward_                                                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_generic_and_cached_binding_agree                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_current_tensors_and_unspecialized_values_are_not_frozen             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_defaults_and_explicit_keyword_values_share_correct_plan             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_unspecialized_integer_width_matches_generic                         |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cached_binding_preserves_backend_tensor_specialization              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_custom_constexpr_uses_generic_fallback                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_hooks_receive_current_arguments                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_replaced_kernel_cache_entry_refreshes_launch_constants              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_launch_plan_does_not_retain_input_tensors                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_offline_benchmark_clear_also_releases_launch_plans                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cached_binding_requires_explicit_opt_in                             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_unsupported_triton_uses_generic_binding                             |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_disabled_binding_does_not_enter_fast_path                           |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cold_launch_uses_generic_path                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_cached_binding_preserves_custom_specialization_key                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_binding_plans_are_scoped_to_device                                  |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                    | test_mode_change_clears_cached_binding_plans                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_random                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_random_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_positive_definite                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_negative_determinant                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_diagonal                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_singular                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_non_contiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_errors                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_det.py                                 | test_linalg_det_out_errors                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_gems_path_active                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_vector                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_matrix                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_batched                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_blocked                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_matrix                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_tall_monolithic_edge                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_tall_blocked                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_rank_deficient                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_near_singular                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_driver_rejected                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_degenerate                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_square_wy                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_wy                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_3d                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_zero_sized                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_mixed_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_grad                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_double_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_out_invalid                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_invalid_mode                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_input_not_mutated                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_zero_column                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_rank_deficient                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_empty                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_transposed_input                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_unsupported_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_dim_lt_2                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                | test_linalg_vector_norm_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                | test_linalg_vector_norm_backward_extreme_values                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_vector_norm_backward.py                | test_linalg_vector_norm_backward_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                       | test_log_                                                                |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                       | test_log_large_inplace                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                       | test_log_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                       | test_log_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                       | test_log_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_log_.py                                       | test_log_unsupported_dtype_raises                                        |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax                                                         |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_accuracy_log_softmax_out                                            |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_data                                           |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_data_large_reduction                           |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_accuracy_log_softmax_backward_out                                   |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_non_last_dim                                   |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_expanded_grad                                  |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_invalid_dim                                    |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor_                                                        |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor_bool_scalar                                             |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor__value_ranges                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor__broadcast_1d                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                               | test_logical_xor__broadcast_multi                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info                                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info_singular                                               |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info_singular_positions                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info_info_shape                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_info_ignores_nonfinite_pivots                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info_empty_batch_dimensions                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                               | test_lu_with_info_exact_zero_pivot_position                              |      1 |      0 |       0 |        1 |
| tests/test_masked_select.py                              | test_masked_select                                                       |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                 | test_linalg_matrix_exp                                                   |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                 | test_linalg_matrix_exp_batch                                             |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                 | test_linalg_matrix_exp_identity                                          |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp.py                                 | test_linalg_matrix_exp_zero                                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean                                                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty_explicit_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty_rejects_non_floating_input                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_empty_rejects_non_floating_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_reduce_all                                                 |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim                                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_empty_explicit_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_large_k                                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_large_innerdim                                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_keepdim_all_reduce                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_backward_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_explicit_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_use_gems                                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_no_grad_input                                         |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_cpu_keeps_native_path                                 |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_rejects_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_public_rejects_complex                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_dim_none_keepdim                                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_explicit_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_cancellation                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_across_tiles                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_partial_row_groups                              |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_reduction_mean_fp64_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                       | test_mean_backward_large_rows_grid_y                                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_shape                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                      |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_padding                            |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_stride                             |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_groups                             |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_input_size                         |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_none_operand                           |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_dense_operand                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis                                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_int_dtype                                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_intlist_overload                                           |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_identity                                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_result_aliases_input                                       |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_non_contiguous_input                                       |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_empty_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_autograd                                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_out_of_range                                               |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_destination_out_of_range                                   |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_length_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_repeated_axis                                              |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                   | test_moveaxis_0d_out_of_range                                            |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply_                                                           |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply_tensor_scalar_                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply__spec_float                                                |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply__spec_int                                                  |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply__spec_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_multiply_.py                                  | test_multiply_tensor_scalar__spec                                        |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                     | test_nansum                                                              |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                     | test_nansum_dim                                                          |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                     | test_nansum_dim_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                     | test_nansum_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                     | test_nansum_edge                                                         |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                        | test_ne_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                        | test_ne__low_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                        | test_ne_scalar_                                                          |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                        | test_ne_scalar__low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                     | test_nested_select_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                     | test_nested_select_backward_1d_components                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py               | test_nested_view_from_jagged_copy_2d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py               | test_nested_view_from_jagged_copy_1d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py               | test_nested_view_from_jagged_copy_lengths                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py               | test_nested_view_from_jagged_copy_min_seqlen                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_nll_saved_weight_version_check                                      |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_nll_loss2d_forward_preserves_weight_version_check                   |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_nll_loss2d_forward_zero_weight_mean_nan_contract                    |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_nll_loss2d_forward_all_ignored_index_contract                       |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_out_of_range_target_rejected_in_isolated_process                    |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_undefined_loss_gradient_and_contiguous_copy_fastpath                |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_byte_target                                                         |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                              | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                              | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                              | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                              | test_optional_and_fractional_norm                                        |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                              | test_inference_and_training_share_forward_reduction                      |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal_                                                 |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal__low_precision                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal_scalar_                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal_.py                                 | test_accuracy_not_equal_scalar__low_precision                            |      1 |      0 |       0 |        1 |
| tests/test_or_scalar.py                                  | test_or_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_correctness                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_padding_value                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_empty_error                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_high_rank_boundary                                     |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_large_batch_correctness                                |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_invalid_shape                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_scalar_error                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_noncontiguous_boundary                                 |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_mixed_device_error                                     |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_mixed_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                               | test_pad_sequence_zero_output                                            |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_invalid_pixel_shuffle_parameters                                    |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_pixel_shuffle_factors_and_leading_strides                           |      1 |      0 |       0 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_pixel_shuffle_input_mutation                                        |      1 |      0 |       0 |        1 |
| tests/test_polar_backward.py                             | test_inference_bypasses_polar_function                                   |      1 |      0 |       0 |        1 |
| tests/test_polar_backward.py                             | test_polar_rejects_unsupported_dtype_before_launch                       |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_log_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_extrema_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_logsumexp_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_logsumexp_backward_scalar                                    |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_logcumsumexp_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_max_unpool_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_lu_unpack_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_public_backward_apis.py                       | test_public_logsumexp_backward_scalar_nonfinite                          |      1 |      0 |       0 |        1 |
| tests/test_range.py                                      | test_range                                                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward_3d                                        |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward_ascend_edge                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward_ascend_dynamic                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward_ascend_large_grid                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward_ascend_invalid_padding                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                  | test_reflection_pad2d_backward_ascend_cancellation                       |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_repeat                                                              |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_scalar_repeat_has_fresh_storage                                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_repeat_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_repeat_backward_leading_dims_round_between_sums                     |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_repeat_backward_zero_repeat                                         |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_repeat_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_repeat_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                     | test_scalar_repeat_retains_backward_and_fresh_storage                    |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                     | test_resize                                                              |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                     | test_resize_                                                             |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                     | test_resize_view_preserves_storage_offset                                |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                        | test_rms_norm_w8a16_int8                                                 |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                        | test_rms_norm_w8a16_int8_ragged_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_csc                                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_bsc                                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_wrong_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_out                                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_out_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_out_resize                                         |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_out_dtype_mismatch_raises                          |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_large_and_ragged                                   |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_out_slice_no_clobber                               |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                           | test_row_indices_copy_log_and_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                      | test_rsqrt                                                               |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                      | test_rsqrt_                                                              |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                      | test_rsqrt_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                      | test_rsqrt_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                      | test_rsqrt_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_gqa                               |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_broadcast_heads                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_legacy_positional_scale           |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_empty_heads                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_empty_grid                        |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_scaled_dot_product_attention_math_invalid_gqa                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                             | test_scaled_softmax_forward                                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_softmax.py                             | test_scaled_softmax_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_lengths                                              |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_offsets                                              |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_backward_lengths                                     |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_lengths_out                                          |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_offsets_out                                          |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_backward_lengths_out                                 |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_backward_offsets_out                                 |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_backward_offsets                                     |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                             | test_segment_reduce_indices_unsupported                                  |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                    | test_sigmoid                                                             |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                    | test_sigmoid_                                                            |      1 |      0 |       0 |        1 |
| tests/test_sigmoid.py                                    | test_sigmoid_backward                                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_cli_requires_config_and_variant                            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_cli_rejects_unsafe_variant                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_cli_rejects_negative_progress_interval                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_status_and_disabled_progress_have_explicit_output_contract          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_rejects_same_platform_with_different_architectures         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_training_exports_platform_identity_and_retained_architecture        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_routed_training_separates_model_dtype_groups                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_routed_training_excludes_unsupported_rows                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_routed_training_does_not_export_empty_or_failed_collection          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_collection_rows_are_flattened_to_streaming_training_jsonl           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_mul_collection_rows_reuse_derived_variant_inputs                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_collection_failure_uses_workload_not_model_input_dimensions         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_collection_failure_reports_missing_workload_dimensions              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_generic_config_timing_serialization_uses_triton_quantile_order      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_generic_config_progress_interval_handles_environment_values         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_worker_log_forwarding_buffers_partial_lines                         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                    | test_worker_environment_contains_device_and_database_overrides           |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_addmv_kl3.py                        | test_addmv_empty_backward_nonfinite                                      |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_trapz.py                            | test_trapz_backward_large_reduction                                      |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_trapz.py                            | test_trapz_empty_non_reduction_dim                                       |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_trapz.py                            | test_trapz_empty_input_dtype                                             |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_complex_dtypes                                              |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_conjugate_bit_input                                         |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                    | test_adjoint_dispatch_stability                                          |      0 |      0 |       1 |        1 |
| tests/test_arange_start.py                               | test_arange_start_const_runs_bitwise                                     |      0 |      0 |       1 |        1 |
| tests/test_arange_start.py                               | test_arange_start_index_path_bitwise                                     |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                     | test_argmax_all_nan_full_vocab                                           |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                     | test_argmax_all_nan_mid_vocab                                            |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                     | test_argmax_partial_nan_is_in_range                                      |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                     | test_argmax_small_n_all_nan_is_in_range                                  |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                     | test_argmax_metax_wide_last_dim                                          |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                     | test_argmax_metax_wide_fallback                                          |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update_functional.py          | test_batch_norm_with_update_functional_no_running_stats                  |      0 |      0 |       1 |        1 |
| tests/test_cast_Char.py                                  | test_cast_Char_complex                                                   |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                  | test_conj_copy                                                           |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                  | test_conj_copy_out                                                       |      0 |      0 |       1 |        1 |
| tests/test_conj_copy.py                                  | test_conj_copy_with_conj_bit                                             |      0 |      0 |       1 |        1 |
| tests/test_copy_.py                                      | test_hopper_plane_copy                                                   |      0 |      0 |       1 |        1 |
| tests/test_cosine_embedding_loss.py                      | test_cosine_embedding_loss_large_row_offset                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator                                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_identity                                |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_non_contiguous                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_fp64_precision                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out_resizes                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out_non_contiguous                      |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out_rejects                             |      0 |      0 |       1 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_fp8                                                         |      0 |      0 |       1 |        1 |
| tests/test_deg2rad.py                                    | test_deg2rad_fp64_scale                                                  |      0 |      0 |       1 |        1 |
| tests/test_embedding.py                                  | test_evas_embedding_row_shards                                           |      0 |      0 |       1 |        1 |
| tests/test_embedding.py                                  | test_embedding_dense_backward                                            |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_transposed               |      0 |      0 |       1 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                 | test_fill_mem_eff_dropout_mask_                                          |      0 |      0 |       1 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                 | test_fill_mem_eff_dropout_mask__value_range                              |      0 |      0 |       1 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                 | test_fill_mem_eff_dropout_mask__inplace                                  |      0 |      0 |       1 |        1 |
| tests/test_float_power.py                                | test_float_power_scalar_tensor_out                                       |      0 |      0 |       1 |        1 |
| tests/test_foreach_copy_.py                              | test_foreach_copy_compiled_rechecks_shared_storage                       |      0 |      0 |       1 |        1 |
| tests/test_foreach_copy_.py                              | test_foreach_copy_musa_wide_group_contract                               |      0 |      0 |       1 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_native_ref                  |      0 |      0 |       1 |        1 |
| tests/test_fused_moving_avg_obs_fq_helper_backward.py    | test_fused_moving_avg_obs_fq_helper_backward_fp64_full_precision         |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                      | test_hygon_addmm_issue_precision                                         |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                      | test_hygon_addmm_long_vector_layouts                                     |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                      | test_hygon_addmm_long_vector_cancellation                                |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                      | test_hygon_addmm_zero_alpha_ignores_nonfinite_inputs                     |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                      | test_hygon_addmm_long_vector_out_alias                                   |      0 |      0 |       1 |        1 |
| tests/test_hygon_addmm_precision.py                      | test_hygon_addmm_long_vector_zero_strides                                |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_int32_wide_bound                                          |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_inplace_rejects_expanded_destination                      |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_bf16_repeated_exact_sum                                   |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_bf16_high_precision_reference                             |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_alias_byte_ranges                                         |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_empty_validates_alpha                                     |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_layout_contract                                           |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_empty_contract                                            |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_rejects_invalid_metadata                                  |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_scalar_contract                                           |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_alias_contract                                            |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_lazy_negative_values                                      |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_lazy_negative_index                                       |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_inplace_alias_views                                       |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_revalidates_mutated_index                                 |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_rejects_device_mismatch                                   |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_large_source_address                                      |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_bf16_preserves_fp32_alpha                                 |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_fp16_rejects_finite_alpha_overflow                        |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty               |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                  | test_index_add_singleton_noncanonical_stride                             |      0 |      0 |       1 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_noncontiguous_indices                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_underdetermined_blocked_fp64                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_tall_blocked_fp64                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_fp64                                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_complex_fallback                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_lstsq.py                               | test_linalg_lstsq_square_wy_fp64                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_matmul.py                              | test_linalg_matmul_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_kunlunxin_paths                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_out_kunlunxin_tsqr                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_tsqr_complete_not_supported                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_qr.py                                  | test_linalg_qr_tsqr_wide_not_supported                                   |      0 |      0 |       1 |        1 |
| tests/test_log_softmax.py                                | test_log_softmax_backward_fp64                                           |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                       | test_mean_backward_fp64_large_grad                                       |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight                                        |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_size_inferred                          |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_params                                 |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_out                                    |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_special_values                         |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_rejects_backward                       |      0 |      0 |       1 |        1 |
| tests/test_multiply_.py                                  | test_multiply__low_precision_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_multiply_.py                                  | test_klx_multiply_conjugate_destination                                  |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_forward_backward.py                | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_norm_backward.py                              | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_pixel_shuffle_backward.py                     | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_polar_backward.py                             | test_nondefault_stream                                                   |      0 |      0 |       1 |        1 |
| tests/test_polar_backward.py                             | test_polar_rejects_mixed_inputs                                          |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                     | test_repeat_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                     | test_kunlun_repeat_backward_launch_entry                                 |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                     | test_thead_scalar_repeat_integer_count                                   |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                     | test_iluvatar_repeat_high_rank                                           |      0 |      0 |       1 |        1 |
| tests/test_rsqrt.py                                      | test_rsqrt_backward_single_kernel                                        |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math.py          | test_flaggems_sdpa_math_dispatch_gqa                                     |      0 |      0 |       1 |        1 |
| tests/test_sigmoid.py                                    | test_sigmoid_fp64                                                        |      0 |      0 |       1 |        1 |
| tests/test_sigmoid.py                                    | test_sigmoid_backward_fp64                                               |      0 |      0 |       1 |        1 |
| tests/test_sigmoid.py                                    | test_thead_sigmoid_fp32_matches_aten                                     |      0 |      0 |       1 |        1 |
| tests/test_fractional_max_pool3d_backward.py             | test_accuracy_fractional_max_pool3d_backward                             |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                          |    586 |      1 |     122 |      709 |
|                   filepath                    |                        function                        | passed | skipped | SUBTOTAL |
| --------------------------------------------- | ------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_sinc_backward.py                   | test_vjp                                               |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_sinc_small_values                                 |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_registered_forward_backward                       |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_pointwise_autograd                                |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_sinc_double_backward                              |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_sinc_half_large_input                             |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_mixed_layout_rounding                             |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_wide_inner_row                            |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax                                           |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_underscore_softmax                                |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_underscore_softmax_half_to_float                  |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_out                                       |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_out                              |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward                                  |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_split_reduction                  |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_dim_and_empty                    |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_consumes_forward_output          |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_kernel_attribution               |      1 |       0 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_out_and_strided_grad             |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py               | test_sparse_bsr_tensor_explicit_size                   |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py               | test_sparse_bsr_tensor_infer_size                      |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py               | test_sparse_bsr_tensor_blocksize                       |      1 |       0 |        1 |
| tests/test_sparse_bsr_tensor.py               | test_sparse_bsr_tensor_rejects_wrong_layout            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm                                         |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm_reduce                                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm_dense_noncontiguous                     |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm_rejects_dense_sparse                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm_rejects_shape_mismatch                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm_reduce_rejects_non_csr                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_sparse_mm_reduce_rejects_unknown_reduce           |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_dispatch_reaches_gems_impl                        |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_cpu_inputs_fall_back_without_recursing            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_requires_grad_rejected                            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                       | test_reduce_against_aten_cpu                           |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py          | test_special_erfcx_backward                            |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py          | test_special_erfcx_backward_strides                    |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py          | test_special_erfcx_backward_edges                      |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py          | test_special_erfcx_double_backward                     |      1 |       0 |        1 |
| tests/test_special_erfcx_backward.py          | test_special_erfcx_forward_only_override               |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_backward                              |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_backward_strides                      |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_backward_edges                        |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_double_backward                       |      1 |       0 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_forward_only_override                 |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                | test_special_log_ndtr                                  |      1 |       0 |        1 |
| tests/test_special_ndtr.py                    | test_special_ndtr                                      |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py                                   |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_small_int                         |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_x_zero                            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_y_nan                             |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_value_ranges                      |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_int_grid                          |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_y_boundary                        |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_inf_combos                        |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_params                            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_broadcast                         |      1 |       0 |        1 |
| tests/test_square.py                          | test_square                                            |      1 |       0 |        1 |
| tests/test_square.py                          | test_square_                                           |      1 |       0 |        1 |
| tests/test_square.py                          | test_square_out                                        |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward                                      |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_dim                                  |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_dispatch                             |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_complex                              |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_cpu_scope                            |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes_                                         |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__negative_dims                           |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__non_contiguous                          |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__scalar_and_empty                        |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__aliasing                                |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter                         |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter_identity                |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__invalid_dims                            |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__expanded_overlap                        |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__int_dtypes                              |      1 |       0 |        1 |
| tests/test_tan.py                             | test_tan                                               |      1 |       0 |        1 |
| tests/test_tan.py                             | test_tan_                                              |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py            | test_thnn_fused_lstm_cell                              |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py            | test_thnn_fused_lstm_cell_with_bias                    |      1 |       0 |        1 |
| tests/test_topk_backward.py                   | test_topk_backward                                     |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss                               |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_p1_eps                        |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_extremal_p                    |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_empty_feature_dim             |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw             |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_with_offset |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_edge_cases  |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_large       |      1 |       0 |        1 |
| tests/test_unique_consecutive.py              | test_accuracy_unique_consecutive                       |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_vjp                                               |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_registered_forward_backward                       |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_masked_broadcast                                  |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_index_autograd                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_negative_indices_forward_parity                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_masked_index_does_not_save_input_values           |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py | test_upsample_bilinear2d_aa_backward                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py        | test_accuracy__upsample_nearest_exact1d                |      1 |       0 |        1 |
| tests/test_view_copy.py                       | test_view_copy                                         |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_end_to_end                          |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_direct                              |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_expanded_grad                       |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_empty                               |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_noncontiguous                       |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_forward_only_override               |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_rejected_call_preserves_data        |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_version_increments_exactly_once     |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_grid_capped_at_program_limit        |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_keeps_cpu_autograd                  |      1 |       0 |        1 |
| tests/test_sinc_backward.py                   | test_backward_input_device_guard                       |      0 |       1 |        1 |
| tests/test_softmax.py                         | test_softmax_backward_half_to_float                    |      0 |       1 |        1 |
| tests/test_softmax.py                         | test_hopper_single_tail                                |      0 |       1 |        1 |
| tests/test_softmax.py                         | test_split_grid_limit                                  |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py               | test_special_bessel_y0                                 |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py               | test_special_bessel_y0_small_int                       |      0 |       1 |        1 |
| tests/test_special_bessel_y0.py               | test_special_bessel_y0_rejects_fp8                     |      0 |       1 |        1 |
| tests/test_special_erfcx_backward.py          | test_special_erfcx_backward_negative_views             |      0 |       1 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_backward_negative_views               |      0 |       1 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_backward_fp64                         |      0 |       1 |        1 |
| tests/test_special_i0e_backward.py            | test_special_i0e_backward_fp64_large_inputs            |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_float8                            |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_fp8_grid                          |      0 |       1 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_broadcast_and_promotion       |      0 |       1 |        1 |
| tests/test_vander_kunlunxin.py                | test_vander_large_flat_offset                          |      0 |       1 |        1 |
| TOTAL                                         |                                                        |    107 |      15 |      122 |
