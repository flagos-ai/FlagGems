|                                filepath                                |                                function                                | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py                                  | test_bool_out_input_generation_and_case_identity                       |      1 |      0 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                                  | test_reference_only_uses_bool_out                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d                                               |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public                                        |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_out                                           |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_4d_input                                      |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_dispatch_kernels                              |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_out_4d_input                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_out_overload                           |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_out_overload_4d_input                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_backward                               |      1 |      0 |       0 |        1 |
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
| tests/test_aminmax.py                                                  | test_aminmax_ascend_strided_nan                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_empty_axis                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_wide_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_strided_out                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_sampled_rows                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_out_alias                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_out_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_negative_output                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_validate_both_outputs_before_write                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_inference_output_guard                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_shared_output_version                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_private_output_version                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_grid_stride                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_column_tail                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_overlapping_tail                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_odd_row_pairs                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_same_out                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_ascend_legacy_double_nan                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_zero_ties_in_tail                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_selective_gradient                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_negative_views                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_rounded_ties                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_noncontiguous_and_nan                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                                  | test_aminmax_backward_single_kernel                                    |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_int_promote                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_noncontig                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                                   | test_arccos_zero_size                                                  |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                                   | test_argmin                                                            |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh                                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_various_sizes                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_edge_cases                                                  |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_empty_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_accuracy_asinh_out                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh_                                                            |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                                    | test_asinh__empty_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_one_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_two_dim_identity                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_high_rank_identity                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_alias_semantics                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dtype_neutrality                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_zero_sized                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                               | test_accuracy_atleast_2d_dispatch_stability                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                                | test_batch_norm_backward_elemt                                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_mean                             |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_sum                              |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_weight                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_pos_weight                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window                                                   |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window_periodic                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_cpu                                                   |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                                    | test_cdist                                                             |      1 |      0 |       0 |        1 |
| tests/test_cdist.py                                                    | test_cdist_batched_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_channel_shuffle_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_keeps_first_order_contract                               |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                                | test_clamp_scalar_nonfinite_contract                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_nan.py                                                | test_clamp_tensor_bound_nonfinite_contract                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_index_layouts                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_index_layouts                                |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy                                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out                                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_spec_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_spec_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_value_ranges                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_value_ranges                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_empty_bsr                                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_empty_bsr                                    |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_unchecked_uncoalesced                            |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_unchecked_uncoalesced                        |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_nan_inf_values                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_dense                                   |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_csc                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_coo                                     |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_negative_non_tensor                              |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_negative_dense                               |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_negative_coo                                 |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_negative_wrong_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_noncontiguous_source                             |      1 |      0 |       0 |        1 |
| tests/test_col_indices_copy.py                                         | test_col_indices_copy_out_noncontiguous_out                            |      1 |      0 |       0 |        1 |
| tests/test_conj_physical_.py                                           | test_conj_physical_                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d.py                                         | test_conv_depthwise3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convert_weight_to_int4pack.py                               | test_convert_weight_to_int4pack                                        |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_int                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_out                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_identity_and_metadata                        |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_same_tensor_noop                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_cast                                         |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_strides                                      |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_out_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                     | test_copy_from_and_resize_out_options                                  |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_eps_clamp                                       |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                                   | test_cummin                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                                   | test_cummin_with_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_sparse_coo                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_sparse_compressed                                       |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_matches_reference_table                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                                | test_dense_dim_disjoint_from_native_neighbors                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_autograd                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_misaligned_storage_offset               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_identical_dims_raise                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_empty_diagonal                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                                | test_diagonal_scatter_backward_use_gems_entry                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy_dim_arange                                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy_dim_arange_multi_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy_dim_arange_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                               | test_accuracy__dim_arange_error_behavior                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack                                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_int_bool                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_zero_sized                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_element_order                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_nan_inf                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_mixed_dtype_promotion                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_rejects_mismatched_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_rejects_empty_list                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_rejects_non_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                                   | test_dstack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_forward_only                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_single_bag                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_single_index                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_strided_weighted                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_mixed_indices_negative_padding                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_native_abi                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_ascend_short_bags                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_nonfinite_and_ties                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_empty_table                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_values                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_after_warmup                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_invalid_metadata                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_default                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_default_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_permuted                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_default_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward_extreme       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py       | test_fake_quantize_per_tensor_affine_cachemask_backward_empty          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_integer_identity                                              |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_infinite_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                      | test_fix_empty_and_zero_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                             | test_float_power_                                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                             | test_float_power_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_list                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_zero_tensor                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_inf_tie_large                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_mixed_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ord0_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_length_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_int_rejected                                |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp                                                             |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_special_values                                     |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_dispatch_registration                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_                                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw__tensor_lr                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_amp                                                   |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_mixed_state                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_channels_last                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_many_tensors                                          |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid_hyperparameter                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_optimizer                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_graph                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_launch_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_bias_correction                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_invalid_lr_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_bulk_validation                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_storage_offsets                                       |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather                                                            |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather_strided_index                                              |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                                   | test_gather_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8                                                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                      |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes               |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                    |      1 |      0 |       0 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows        |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                               | test_hardshrink                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                               | test_hardshrink_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                                        | test_hardtanh_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct                                         |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_range                              |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_weight                             |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bin_ct_with_density                            |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bins_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                                | test_accuracy_histogram_bins_tensor_nonuniform                         |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac                                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_x_zero                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_a_one                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_boundary_large_x                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_asym                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_asym_large                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_inf_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_extreme_ratios                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_large_a_small_x                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_series_cf_boundary                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_asym_threshold                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_large_a_moderate_x                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_log_uniform                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                                  | test_igammac_composed_baseline_matches_torch                           |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_                                                       |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_strides                                                |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_strided_graph                                          |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_out_of_range_leaves_input_unchanged                    |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                              | test_index_copy_int32_dim0_views                                       |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner                                                             |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_1d_dot                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_matvec                                                      |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_empty_contraction                                           |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_2d                                                          |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_dtype_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                                    | test_inner_contraction_mismatch                                        |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                               | test_is_nonzero                                                        |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                               | test_is_nonzero_exception                                              |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf                                                          |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_statistics                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_large_m                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_output_mask                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_from_forward                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_direct_empty_statistics                                |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_empty_statistics                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_fp32_forward_backward                |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_narrow_fp32_rows                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_empty_affine_contract                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_negative_view                                          |      1 |      0 |       0 |        1 |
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
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                                       | test_linalg_lu_backward_forward_unchanged                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_common                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_large                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_out_parameter                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_linalg_matrix_power_out                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_out_missing_raises                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                                      | test_invalid_shape_rejected                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_lower_left                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_upper_left                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_right                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_unitriangular                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_batched                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_batched_multiblock                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_grid_above_core_count                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_linalg_solve_triangular_out                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_large_n_f64                                                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                                 | test_linspace                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                              | test_log_normal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                              | test_log_normal__empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_positive_definite                                          |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_batch                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_negative_and_singular                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_tiny_nonzero_pivots                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_noncontiguous_and_exported_api                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_ascend_pivot_signs                                         |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_rejects_autograd                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                                   | test_logdet_errors                                                     |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                                 | test_logspace                                                          |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy                                                    |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_int                                                |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_out                                                |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_2d                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_3d                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_rank_cases                                                 |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_large_k                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_mismatched_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_incompatible_shapes                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_scalar_operand                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_integral_input                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_registered_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_grad                                                       |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_resizes_buffer                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_rank_cases                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                                   | test_matmul_out_wrong_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                               | test_max_pool1d_default_stride                                         |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward_scalar_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num                                                        |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                                   | test_native_channel_shuffle                                            |      1 |      0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative                                                          |      1 |      0 |       0 |        1 |
| tests/test_negative.py                                                 | test_negative_low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_accuracy_nested_tensor_size                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_from_strided_buffer                            |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_empty_nested                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_scalar_nesting                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_cpu_nested                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_non_nested_error                               |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_size.py                                       | test_nested_tensor_size_registered_on_autograd_key                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter                                                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_                                                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_out_none                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_inplace_is_self                                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_rejects_out                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_edge_values                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_nan                                                     |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_infinity                                                |      1 |      0 |       0 |        1 |
| tests/test_nextafter.py                                                | test_nextafter_small_values                                            |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero                                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_exact_storage_and_tuple_axes                              |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_uses_aten_output_strides                                  |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_dynamic_tile_boundaries                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_matrix_all_and_one_missing                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_leaf_not_modified                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_zero_gradient_ownership                                           |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_generator_dense_grad_and_version                   |      1 |      0 |       0 |        1 |
| tests/test_normal_backward_.py                                         | test_normal_inplace_zero_backward_active_stream                        |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot                                                           |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_inference_mode                                            |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_wide                                                      |      1 |      0 |       0 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_offset_and_reuse                                          |      1 |      0 |       0 |        1 |
| tests/test_pad.py                                                      | test_pad                                                               |      1 |      0 |       0 |        1 |
| tests/test_patch_util.py                                               | test_vllm_extension_legacy_and_stable_abi_fallback                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition                                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_tiles                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_rejects_nonpositive_max_grid              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_balance_grid_defaults_off                          |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_codegen_config_accepts_balance_grid_opt_in                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_partition_covers_each_tile_once                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_generated_wrapper_source_and_runtime_partition      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_cache_isolation                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                           | test_balanced_grid_real_kernel_covers_non_power_of_two_tail            |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_tensor_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                      | test_pow_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_randn.py                                                    | test_randn                                                             |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_dispatch_and_autograd                                  |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal                                                        |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_functional                                    |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_division_keeps_input_precision                               |      1 |      0 |       0 |        1 |
| tests/test_reciprocal.py                                               | test_fp64_pointwise_backward_and_strided_upstream_gradient             |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu                                                              |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_boundary                                            |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_registered_fallthrough                              |      1 |      0 |       0 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_nan_result                                          |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_replication_pad2d_backward.py                               | test_replication_pad2d_backward_grad_input                             |      1 |      0 |       0 |        1 |
| tests/test_resolve_conj.py                                             | test_resolve_conj                                                      |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell                                            |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_non_contiguous                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_zero_sized                                 |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_invalid_input                              |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_autograd_graph                             |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_keyword_arguments                          |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval                                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_sampling                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_sampling                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_generator                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_generator                                |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_eval_is_side_effect_free                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_is_side_effect_free                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_aliasing                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_aliasing                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_invalid_args                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_invalid_args                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train_ascend                                     |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_ascend                             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides_ascend                            |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides_ascend                    |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_stream_advances_ascend             |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_high_seed_ascend                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_eval_replay_consistent_ascend            |      1 |      0 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                                         | test_rwkv_mmsparsity                                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward          |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable_backward.py | test_scaled_dot_product_fused_attention_overrideable_backward_mask     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_add_                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce.py                                           | test_scatter_reduce_multiply_                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_index_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_supplied_gradient                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_preserves_native_layout                            |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_forward_preserves_storage_layout                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_output_inplace_mutation_then_backward                             |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_dense_fused_forward_with_strided_source                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_plan_cache_is_bounded                                      |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu                                                              |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_edge_cases                                                   |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_forward_backward_edge                                        |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                     | test_silu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_predictor_dependency_failure_is_shared_across_models              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_predictor_preflight_initializes_once_under_concurrency            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_missing_fused_model_keeps_unfused_model_enabled                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_ascend_sharing_is_opt_in_per_tuner                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_native_model_miss_does_not_disable_shared_lookup                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_libtuner_sharing_option_separates_best_config_cache               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_failure_isolates_platform_dtype_and_recovery                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_identity_discovery_failure_recovers_without_stale_state           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_direct_tuner_retry_bypasses_best_config_cache                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                           | test_dispatch_switches_only_for_current_model                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_preserves_base_and_overlays_children    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_duplicate_children              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_unexpected_new_identity         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                         | test_assemble_platform_package_rejects_unexpected_final_identity       |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_wide_integer_columns                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_strided_out_dispatch                                    |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_column_batches                                          |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_complex_dtypes                                            |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_conjugate_bit_input                                       |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                                  | test_adjoint_dispatch_stability                                        |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                                   | test_arccos_range_fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                                   | test_arccos_special_values_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_tail_masks                                                 |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_nan_across_tiles                                           |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_noncontiguous                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_scalar_empty_outer                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_invalid                                                    |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_int64_nonlast                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_flat_nan_precedes_neg_inf                                  |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                                   | test_argmin_fp16_nonlast_dimension                                     |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                        | test_beam_search_score                                                 |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                        | test_beam_search_score_                                                |      0 |      0 |       1 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar_                                                |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double                                                       |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_strided                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_special_values                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_integer_limits                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_autograd                                              |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_negative_view                                         |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_sparse                                                |      0 |      0 |       1 |        1 |
| tests/test_channel_shuffle_backward.py                                 | test_backward_cached_launch_stream_and_fresh_values                    |      0 |      0 |       1 |        1 |
| tests/test_clamp_nan.py                                                | test_hygon_clamp_contiguous_tensor_nan                                 |      0 |      0 |       1 |        1 |
| tests/test_cosine_similarity.py                                        | test_cosine_similarity_fp64                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dropout_pos_rejected                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dropout_neg_degrades_to_zero             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_scale                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_attn_bias_shapes                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_dual_dim_bias                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_onesided_cumseq_rejected                 |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_varlen_rejected                          |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_backward.py                                 | test_cudnn_attention_backward_value_head_dim                           |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                                   | test_dstack_mixed_real_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_hygon_alignment                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_large_float64                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_mthreads_launch                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_iluvatar_max                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                            | test_embedding_bag_iluvatar_masked_indices                             |      0 |      0 |       1 |        1 |
| tests/test_foreach_norm_backward.py                                    | test_foreach_norm_backward_ords                                        |      0 |      0 |       1 |        1 |
| tests/test_frexp.py                                                    | test_frexp_backward_float64_unsupported                                |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_native                                                |      0 |      0 |       1 |        1 |
| tests/test_fused_adamw_.py                                             | test_fused_adamw_alignment_classes                                     |      0 |      0 |       1 |        1 |
| tests/test_glu_jvp.py                                                  | test_glu_jvp                                                           |      0 |      0 |       1 |        1 |
| tests/test_glu_jvp.py                                                  | test_glu_jvp_non_contiguous                                            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_dtypes_tails                                    |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_changing_expert_rows                            |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_fp8_partial_n_tile                              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | test_grouped_gemm_w8a8_fp8_single_row_tail_expert                      |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                       |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail             |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups     |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes              |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_pipeline                   |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups     |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_changing_expert_rows       |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_specialized_paths          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_gemv_long_runs             |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_rejects_bad_input          |      0 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                                        | TestHygonGroupedGEMM.test_grouped_gemm_w8a8_split_k_fallback           |      0 |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                          | test_hygon_remainder_signed_divisors                                   |      0 |      0 |       1 |        1 |
| tests/test_isposinf.py                                                 | test_isposinf_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_mthreads_outlier_mean                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_backward_mthreads_vendor_dispatch                      |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_statistics_dtype_matches_aten                          |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_contract                                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_strides                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_special_values                                          |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_real_shape                                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_errors                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_exact_segments                                          |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_core_shapes                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layernorm_large_normalized_extents                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_saved_statistics_backward                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_native_layer_norm_fp32_statistics                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_nvidia_paths                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_fp32_affine_noncontiguous                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_layer_norm_empty_rows                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_fp64                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                               | test_operator_contract_layer_norm_fp64_backward                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_residual_f64                                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                                  | test_no_tle_fallback                                                   |      0 |      0 |       1 |        1 |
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
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4                                       |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4_nonfinite                             |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4_stable_lu                             |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_fp64_large_batch_4x4_pathological                          |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                                   | test_logdet_rejects_complex                                            |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_complex                                            |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_conjugate_view                                     |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                           | test_make_dual_copy_neg_view                                           |      0 |      0 |       1 |        1 |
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
| tests/test_mm_w8a8.py                                                  | test_mm_w8a8_mthreads_long_k_tail                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                                  | test_mm_w8a8_mthreads_long_k_fp32                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_special_values                                   |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_storage_offset                                   |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_fallback                                         |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_scalar_delegates                                 |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_metadata_delegates                               |      0 |      0 |       1 |        1 |
| tests/test_negative.py                                                 | test_negative_fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_complex_strided_predicate                                 |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_musa_compact_provider                                     |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_wide_column_offsets                                       |      0 |      0 |       1 |        1 |
| tests/test_normal_backward_.py                                         | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_one_hot.py                                                  | test_one_hot_c588_dispatch                                             |      0 |      0 |       1 |        1 |
| tests/test_randn.py                                                    | test_randn_large_output_offsets                                        |      0 |      0 |       1 |        1 |
| tests/test_reciprocal.py                                               | test_reciprocal_backward_single_kernel                                 |      0 |      0 |       1 |        1 |
| tests/test_relu.py                                                     | test_relu_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_rnn_tanh_cell.py                                            | test_accuracy_rnn_tanh_cell_complex_rejected                           |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_train                                            |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train                                    |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_output_strides                                   |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_output_strides                           |      0 |      0 |       1 |        1 |
| tests/test_rrelu_with_noise.py                                         | test_rrelu_with_noise_inplace_train_multi_device_ascend                |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                                  | test_prepared_current_stream_and_hooks                                 |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                                  | test_select_scatter_operand_device_guard                               |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_forward_contract                                       |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_grid_balance_shapes                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_empty                                                  |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_special_values                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_noncontiguous_uses_common_fallback                     |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_public_path_record                                     |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_inplace_keeps_alias                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_direct_backward_stays_common                           |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_registrar_scope                                        |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_supported_contiguous_uses_single_route                 |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_metax_silu_large_noncontiguous_uses_generic_fallback              |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_fake_tensor_dispatch                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_fake_dynamic_shape                                           |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_functional_fake_tensor                                       |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_meta_tensor                                                  |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_under_torch_compile                                          |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_under_torch_compile_no_grad_modes                            |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_fake_tensor_noncontiguous                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                     | test_silu_under_torch_compile_noncontiguous                            |      0 |      0 |       1 |        1 |
| tests/test_nonzero.py                                                  | test_nonzero_conjugate_view                                            |      0 |      1 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_uses_cropped_region                              |      0 |      1 |       0 |        1 |
| tests/test_pad.py                                                      | test_circular_padding_negative_crop_on_strided_view                    |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                        |    517 |      3 |     178 |      698 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_slice_scatter.py                          | test_slice_scatter                                                       |      1 |       0 |        1 |
| tests/test_slice_scatter.py                          | testslice_scatter_with_self_overlapping_input                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d                                               |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_bias                                          |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_strided_bias                                  |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_output_padding_dilation                       |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                  | test_slow_conv_transpose3d_scalar_stride                                 |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort                                                                |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_packed_merge_reuses_int64_index_buffer                              |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable                                                         |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_stable_odd_hiddensize                                          |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims                                  |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims_zero_nnz                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py     | test_sparse_compressed_tensor_with_dims_fill_matches_validated           |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_single_diagonal                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_multiple_diagonals                                          |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_various_offsets                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_non_square                                                  |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_empty                                                       |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_layouts                                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_1d_scalar_promotion                                         |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_offsets_dtype                                               |      1 |       0 |        1 |
| tests/test_spdiags.py                                | test_spdiags_duplicate_offsets                                           |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln                                                     |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_edge_cases                                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_special_x                             |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_n_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_x_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_out                                   |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py             | test_special_modified_bessel_i0                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py             | test_special_modified_bessel_i0_out                                      |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy                                               |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_different_dims                                |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_edge_cases                                    |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma                                                      |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_statistics                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_randomness                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_tiny_alpha                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_reproducible                               |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_non_floating                                 |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_advances_state                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_native_autograd_contract                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward                                             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_enters_custom_function                      |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_noncontiguous_and_expanded_grad             |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_small_alpha_taylor_branch                   |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_empty_and_scalar                            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_needs_input_grad                            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_first_order_only                            |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum                                                                 |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_full_reduction_fp16_partial_overflow                        |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_large_ascend_reduction_tile                                     |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_ascend_grid_stride                                              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim                                                             |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out                                                         |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_out                                                             |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_launch_grid_limit                                               |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_output_does_not_launch                                |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_real_core_dim_limit                                         |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_forced_grid_stride                                          |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_grid_stride_noncontiguous_dtype                             |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_broadcast_gradient_core_dim                                 |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_full_reduction_forced_grid_stride                               |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_review                                                |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_empty_review                                                    |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_out_noncontiguous_review                                        |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_partial_precision_review                                        |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_bool_counts_true                                            |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_narrow_int_accumulates_in_int64                             |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_reduction_half_partial_accumulation                                 |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_reduction_sum_out_resize_and_stride                                 |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_reduction_empty_reduction_identity                                  |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out_preserves_strided_buffer                                |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_fractional_cast                                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_sum_across_tiles                                      |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_sum_strided_out                                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_optional_dimension                                          |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_optional_dimension_gradient                                 |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take                                                                |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out                                                            |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_negative_index                                                 |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_of_bounds                                                  |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_resizes_empty_tensor                                       |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_rejects_mismatched_dtype                                   |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_empty                                                          |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_multidim_index                                                 |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_covers_every_primitive_the_ops_call                    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_reports_only_absent_names                          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_accepts_var_keyword                                |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unreadable_signature_defers                        |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unwraps_triton_builtins                            |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_honours_the_environment_opt_out                               |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_disabled_spellings                                              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_not_disabled_by_other_values                                    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_reports_a_reason_when_unavailable                             |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_handles_runtime_error_from_tle_getattr                        |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_is_recognised_by_module_and_name                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_unrelated_errors_are_not_compile_errors                             |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_recognised_through_a_subclass                         |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_distinguishes_the_deepest_frame                |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_ignores_unrelated_exception_types              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_helpers_agree_with_each_other                                  |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_is_a_power_of_two_within_bounds                           |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_never_returns_zero_for_an_overwide_row                    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_shrinks_as_live_tiles_grow                                |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_matches_triton_above_zero                                 |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_documented_difference_at_zero                             |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates                                                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates_on_an_empty_index                                 |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                     | test_to_sparse_backward_sparse_grad                                      |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                     | test_to_sparse_backward_dense_grad                                       |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices                                                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices                                                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_default_options                                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_default_options                                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_sparse_int64_extremes                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_sparse_int64_extremes                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_far_offset_fast_paths                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_far_offset_fast_paths                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_int32_emitted_value_boundary                           |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_int32_emitted_value_boundary                           |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_unrepresentable_int32_value                    |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_unrepresentable_int32_value                    |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_invalid_arguments                                      |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_invalid_arguments                                      |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_size_overflow                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_size_overflow                                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_allocation_size_overflow                       |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_allocation_size_overflow                       |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward                                                      |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_end_to_end                                           |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_end_to_end_backward_node                             |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_expanded_grad                                        |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_empty                                                |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_expanded_gradient                                    |      1 |       0 |        1 |
| tests/test_uniform_.py                               | test_uniform_                                                            |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_acc_false                                          |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_acc_true                                           |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_index_dtype                                        |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_error_all_none                                     |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_error_too_many_indices                             |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_mixed_none_and_tensor                              |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_layout                                  |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_impulse                                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_resize                                  |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_invalid                                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_out_error                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_deterministic                           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_nonfinite_cpu_reference                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_extreme_positive_scale                  |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_contiguous                   |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_channels_last_tiles                     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_strided_tiles                           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_cpu_legacy_reference                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_native_device_scales                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_scale_contract                          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_scale_contract               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_resize                       |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_mismatch                     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_invalid                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_requires_positive_scales                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_deterministic                           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_accumulates_fp32                        |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_int64_address                           |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_direct                                              |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_end_to_end                                          |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_bridge_wired                                        |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_sparse_seed_cotangent                               |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_noncontiguous_grad                                  |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_hybrid_dense_dims                                   |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_empty                                               |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_rejects_non_coo                                     |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_coo_skips_override_on_capture_failure                        |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_preserves_native_autograd_for_non_coo               |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_keeps_coo_hybrid_on_bridge                          |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_forward_unchanged                                            |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_fresh_tensor                                                |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_bumps_on_inplace_ops                                        |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_inplace_under_no_grad                                       |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_views_share_base_counter                                    |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_noncontiguous_and_strided_views                             |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_dtype_sweep                                                 |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_sparse_layouts                                              |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_inference_mode_raises                                       |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_meta_tensor                                                 |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_matches_reference_table                                     |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_dispatch_sentinel_composite_key                             |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_disjoint_from_native_neighbors                              |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_non_tensor_input                                            |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_bump_sequence_matches_native                                |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_                                                              |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_special_values_                                               |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_tensor_scalar_                                                |      1 |       0 |        1 |
| tests/test_sort.py                                   | test_sort_scalar                                                         |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_empty                                                          |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_invalid_dim                                                    |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_singleton_does_not_alias_input                                 |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_singleton_noncontiguous_input                                  |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_rejects_oversized_logical_extent                               |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_preserves_signed_zero_bits                                     |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero              |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_sort_nan_ordering_is_path_independent                               |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_hygon_radix32_preserves_nan_and_signed_zero                         |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_metax_radix_preserves_nan_and_signed_zero                           |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_metax_dense_int64_merge_large_row_ties                              |      0 |       1 |        1 |
| tests/test_sort.py                                   | test_hygon_long_wide_int64_key_path                                      |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w                                      |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_of_domain                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out                                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_small_int                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_rejects_fp8                          |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_small_int                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py         | test_special_chebyshev_polynomial_w_out_rejects_fp8                      |      0 |       1 |        1 |
| tests/test_special_laguerre_polynomial_l.py          | test_special_laguerre_polynomial_l_scalar_float64_precision              |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w                              |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_non_finite                   |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_n_out_of_range               |      0 |       1 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_float64                                      |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_strided_out                                                |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_non_inner_tiles                                            |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_out_alias                                                  |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_review_reduction_complex_public_contract                            |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_review_sum_complex_out_public                                       |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_sum_complex_raw_storage                               |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_float_to_integer                                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_keywords_exist_in_this_build                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_degrades_on_compile_error_and_memoizes                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_propagates_a_real_bug                                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_strict_mode_raises_instead_of_degrading                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_passes_arguments_through_and_returns_the_fast_result           |      0 |       1 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_kernel_ran                                           |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_fp64_opmath                             |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected                  |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_preserves_fp64                          |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_uint8                                   |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_iluvatar_rejects_fp64                   |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_klx_wide_axis_boundary                  |      0 |       1 |        1 |
| tests/test_values_backward.py                        | test_values_backward_lazy_negative                                       |      0 |       1 |        1 |
| tests/test_values_backward.py                        | test_values_backward_complex_negative_view                               |      0 |       1 |        1 |
| tests/test_values_backward.py                        | test_values_backward_kernel_ran                                          |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    212 |      47 |      259 |
