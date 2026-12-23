|                             filepath                              |                                function                                | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py                             | test_bool_out_input_generation_and_case_identity                       |      1 |      0 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                             | test_reference_only_uses_bool_out                                      |      1 |      0 |       0 |        1 |
| tests/test_Concat.py                                              | test_Concat                                                            |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                         | test__pin_memory                                                       |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                         | test__pin_memory_registered_on_cpu_key                                 |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                                        | test_underscore_weight_norm                                            |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                                 | test_accuracy_adaptive_avg_pool1d_forward                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                        | test_adaptive_max_pool3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                            | test_addcdiv_                                                          |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_real_dtypes                                               |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_0d                                                        |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_1d_matches_native_error                                   |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_mutation_through_view                                     |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_matches_native_view_table                                 |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_diagnostics_parity                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_accuracy_aminmax_no_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax                                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_zero                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_inf                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_int                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_nan                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_out_resizes_and_aliases                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_out_rejects_mismatch                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_empty_matches_aten                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_coordinate_view                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_no_dim_strided                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_strided_nan                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_empty_axis                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_wide_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_strided_out                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_sampled_rows                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_out_alias                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_out_contract                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_negative_output                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_validate_both_outputs_before_write                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_inference_output_guard                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_shared_output_version                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_private_output_version                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_grid_stride                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_column_tail                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_overlapping_tail                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_odd_row_pairs                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_same_out                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_ascend_legacy_double_nan                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_zero_ties_in_tail                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_selective_gradient                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_registered_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_negative_views                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_rounded_ties                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_noncontiguous_and_nan                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_single_kernel                                    |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                              | test_arccos__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                              | test_argmin                                                            |      1 |      0 |       0 |        1 |
| tests/test_assert_async.py                                        | test_assert_async                                                      |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                            | test_attention_mask_broadcast_gqa                                      |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_elemt.py                                    | test_batch_norm_elemt                                                  |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_backward_real_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_backward_uses_gems_compute                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_bernoulli_tensor_real_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_bernoulli_backward_                                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_bernoulli_backward__leaf_error_preserves_input                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_bernoulli_backward_strided_storage                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_zero_backward_results_are_independent                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_zero_backward_accumulates_into_existing_leaf_grad                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_bernoulli_tensor_backward_                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_registered_bernoulli__gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar_tensor.py                           | test_bitwise_and_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                 | test_bitwise_right_shift                                               |      1 |      0 |       0 |        1 |
| tests/test_bitwise_right_shift.py                                 | test_bitwise_right_shift_                                              |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_aligned                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_einsum_shapes                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_rejects_non_int8                                         |      1 |      0 |       0 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_output_arguments                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                                | test_celu                                                              |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                                | test_celu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward_expanded_grad                                      |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward_strided_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward_unused_chunk                                       |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward_empty_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward_more_chunks_than_elems                             |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_backward_accumulates                                        |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_forward_is_a_view                                           |      1 |      0 |       0 |        1 |
| tests/test_chunk_backward.py                                      | test_chunk_through_dispatch                                            |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_input                                |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_memory_format                                      |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_dtype_mismatched_grad                              |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_backward_accumulates_into_grad                     |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_empty                                              |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_is_an_identity_pass_through                        |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                         | test_concatenate                                                       |      1 |      0 |       0 |        1 |
| tests/test_concatenate.py                                         | test_concatenate_empty_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                              | test_conv3d                                                            |      1 |      0 |       0 |        1 |
| tests/test_conv3d.py                                              | test_conv3d_padding                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d_bias                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d_dilation                                         |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d_groups                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d_output_padding                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_inplace_same_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_flat_grid_cap_stays_in_bounds                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_inplace_broadcast                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_inplace_dtype_fallback                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_inplace_mixed_dtype_triton                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_functional_same_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_functional_broadcast                                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_contiguous_boundaries_exact                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_empty_exact                                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_noncontiguous_source_exact                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_noncontiguous_destination_exact                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_dtype_conversion_matches_cpu                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_broadcast_sources_exact                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_unaligned_storage_offset_exact                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_preserves_special_values_exact                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_across_devices_exact                                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_across_devices_is_refused_when_re_entered                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_identical_alias_is_a_no_op                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_functional_shapes_exact                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_functional_strided_template_exact                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_functional_cross_dtype_exact                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_splits_when_wider_than_pointwise_can_index                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_flat_grid_never_exceeds_core_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_capped_grid_covers_every_tile                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_flat_kernel_offset_widths_agree                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_real_large_input_exact                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_ascend_review_lazy_bits                                      |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_ascend_review_overlap                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_ascend_review_lazy_same_storage                              |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                                | test_copy_ascend_review_component_capped_offsets                       |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                               | test_cosine_embedding_loss                                             |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                              | test_cummin                                                            |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                              | test_cummin_with_nan                                                   |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_sparse_coo                                              |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_sparse_compressed                                       |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_matches_reference_table                                 |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                           | test_dense_dim_disjoint_from_native_neighbors                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_autograd                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_misaligned_storage_offset               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_identical_dims_raise                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_empty_diagonal                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                           | test_diagonal_scatter_backward_use_gems_entry                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange                                               |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange_multi_dim                                     |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy_dim_arange_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                          | test_accuracy__dim_arange_error_behavior                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack                                                            |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_int_bool                                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_zero_sized                                                 |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_element_order                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_nan_inf                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_mixed_dtype_promotion                                      |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_mismatched_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_empty_list                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_rejects_non_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                              | test_dstack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag                                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_forward_only                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_single_bag                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_single_index                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_strided_weighted                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_mixed_indices_negative_padding                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_native_abi                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_ascend_short_bags                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_nonfinite_and_ties                                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_empty_table                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_values                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_after_warmup                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_invalid_metadata                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_default                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_default_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_permuted                                                    |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty                                                             |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_default_dtype                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                 | test_exp_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py | test_fake_quantize_learnable_per_channel_affine_backward_extreme       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_backward.py  | test_fake_quantize_per_tensor_affine_cachemask_backward_empty          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_range                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_integer_identity                                              |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_empty_and_zero_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_                                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                        | test_float_power_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_frac_.py                                               | test_frac_                                                             |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py                      | test_functional_sym_constrain_range                                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_forward_autograd_bridge                    |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_rejects_invalid_inputs                     |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_mask_semantics                             |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge                                                                |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge_native_nondifferentiability                                    |      1 |      0 |       0 |        1 |
| tests/test_ge.py                                                  | test_ge_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d                                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_oh_ne_iw                                          |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_nearest_half_integer                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d.py                                     | test_grid_sampler_2d_dim_one_reflection                                |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt                                                                |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_native_nondifferentiability                                    |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_scalar_rounding_no_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_wrapped_integer_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                                  | test_gt_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_                                                        |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardswish.py                                           | test_hardswish_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_heaviside_.py                                          | test_heaviside_                                                        |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                              | test_accuracy_hstack                                                   |      1 |      0 |       0 |        1 |
| tests/test_hstack.py                                              | test_exception_hstack                                                  |      1 |      0 |       0 |        1 |
| tests/test_igamma_.py                                             | test_igamma_                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add                                                         |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_contiguous_suffix                                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_inplace_contiguous_suffix                               |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_invalid_index                                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_empty_index                                             |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_repeated_indices                                        |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_graph_replay                                            |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_short_invalid_preserves_input                           |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_multiblock_bounds                                       |      1 |      0 |       0 |        1 |
| tests/test_index_add.py                                           | test_index_add_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy                                                      |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy                                                     |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_out_noncontiguous_out                               |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_noncoo_layout_raises_not_implemented                |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                             | test_irshift                                                           |      1 |      0 |       0 |        1 |
| tests/test_irshift.py                                             | test_irshift_edge_cases                                                |      1 |      0 |       0 |        1 |
| tests/test_isnan.py                                               | test_isnan                                                             |      1 |      0 |       0 |        1 |
| tests/test_isnan.py                                               | test_isnan_backward_non_differentiable                                 |      1 |      0 |       0 |        1 |
| tests/test_kron.py                                                | test_kron                                                              |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                               | test_less_                                                             |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                               | test_less_scalar_                                                      |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                               | test_less__low_precision                                               |      1 |      0 |       0 |        1 |
| tests/test_less_.py                                               | test_less_scalar__low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                          | test_linalg_householder_product                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                          | test_linalg_householder_product_batched                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu.py                                           | test_linalg_lu                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu.py                                           | test_linalg_lu_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_edge                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_1d_rejected                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_same_dim_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_unsupported_ord_rejected                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_out                                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve.py                                        | test_linalg_solve                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve.py                                        | test_linalg_solve_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_input_only                                   |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_weight_only                                  |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_bias_only                                    |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                          | test_log_normal                                                        |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                          | test_log_normal_params                                                 |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                          | test_log_normal_moments                                                |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                          | test_log_normal_moments_large_std                                      |      1 |      0 |       0 |        1 |
| tests/test_log_normal.py                                          | test_log_normal_large_shapes                                           |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp                                                      |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_autograd_chain                              |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_non_contiguous                              |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_negative_and_middle_dim                     |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_wide_range                                  |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_zero_length                                 |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_scalar_input                                |      1 |      0 |       0 |        1 |
| tests/test_logcumsumexp.py                                        | test_logcumsumexp_backward_use_gems_entry                              |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                                      | test_logit_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_logit_backward.py                                      | test_logit_backward_eps                                                |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT                                                                |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_shares_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_mT.py                                                  | test_mT_rank1_raises                                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                             | test_masked_softmax_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                          | test_max_pool1d                                                        |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                          | test_max_pool1d_default_stride                                         |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum                                                           |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_single_side                                      |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_ties                                             |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_nan                                              |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_signed_zero                                      |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_direct_entry                                     |      1 |      0 |       0 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_zero_numel                                       |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_mm_w8a8_int8_strides                                              |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_scaled_empty_bias                                                 |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_tensor_scales_without_bias                                        |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_prequantized                                                      |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_long_k_overflow                                                   |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_mixed_scales                                                      |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_graph_updates                                                     |      1 |      0 |       0 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_invalid                                                           |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss                                                 |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_forward_backward_consistency                    |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_out_variants                                    |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_empty_batch                                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_unbatched_none_is_scalar                        |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_noncontiguous_inputs                            |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_rejects_invalid_reduction                       |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_rejects_invalid_p                               |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_validates_shapes_and_dtypes                     |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_requires_vector_target_for_2d_input             |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_requires_vector_weight                          |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_out_of_bounds_target_in_subprocess              |      1 |      0 |       0 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_backward_out_of_bounds_target_in_subprocess     |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_negative_bit_incoming_gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne_                                                               |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne__low_precision                                                 |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne_scalar_                                                        |      1 |      0 |       0 |        1 |
| tests/test_ne_.py                                                 | test_ne_scalar__low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                              | test_nested_select_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_select_backward.py                              | test_nested_select_backward_1d_components                              |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_2d                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_1d                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_lengths                              |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_min_seqlen                           |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_saved_weight_version_check                                    |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_loss2d_forward_preserves_weight_version_check                 |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_loss2d_forward_zero_weight_mean_nan_contract                  |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nll_loss2d_forward_all_ignored_index_contract                     |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_out_of_range_target_rejected_in_isolated_process                  |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_undefined_loss_gradient_and_contiguous_copy_fastpath              |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_byte_target                                                       |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_optional_and_fractional_norm                                      |      1 |      0 |       0 |        1 |
| tests/test_norm_backward.py                                       | test_inference_and_training_share_forward_reduction                    |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_backward                                                          |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_dispatch_and_compute                                              |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_saved_hooks_and_fresh_data                                        |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_batched_ormqr_all_parameter_gradients                             |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_householder_vjp_is_independent_of_tf32                            |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_ormqr_rejects_unsupported_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_ormqr_backward.py                                      | test_backward_private_buffer_does_not_mutate_caller                    |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_broadcast                                       |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_ndim3plus                                       |      1 |      0 |       0 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_broadcast_ndim3plus                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_partition                                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_partition_rejects_nonpositive_tiles                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_partition_rejects_nonpositive_max_grid              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_codegen_config_balance_grid_defaults_off                          |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_codegen_config_accepts_balance_grid_opt_in                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_partition_covers_each_tile_once                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_generated_wrapper_source_and_runtime_partition      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_cache_isolation                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic_balance_grid.py                      | test_balanced_grid_real_kernel_covers_non_power_of_two_tail            |      1 |      0 |       0 |        1 |
| tests/test_prelu.py                                               | test_prelu                                                             |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel                                                             |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_contiguous_view_path                                        |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_copy_path                                                   |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_copy_path_ranks                                             |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_neg_materialized_value                                      |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_rejects_non_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_ravel.py                                               | test_ravel_rejects_sparse_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_list_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_empty_padding                                    |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_4d_input                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_out                                              |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_layout_and_crop                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_writes_out                                |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_interleaved                               |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_out_alias                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_wide                                      |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad3d.py                                    | test_reflection_pad3d_ascend_large_strided                             |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_int                                        |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_int_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_repeat_interleave.py                                   | test_repeat_interleave_self_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as                                                         |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_                                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_mismatched_numel                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_broadcastable                                       |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__non_broadcastable                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous_template                                 |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__spec_shapes                                            |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_broadcast_spec_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_error_numel_spec                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_valid_numel_spec                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_empty_spec_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_non_contiguous_spec_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_model_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__spec_model_shapes                                      |      1 |      0 |       0 |        1 |
| tests/test_resize_as.py                                           | test_resize_as__valid_numel_spec                                       |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune                                                     |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune_all_kept                                            |      1 |      0 |       0 |        1 |
| tests/test_rowwise_prune.py                                       | test_rowwise_prune_none_kept                                           |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_all_negative_logits     |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_weights_match_output    |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_src                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_                                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_2d_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add                                                       |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_add_2d                                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter.py                                             | test_scatter_src_                                                      |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_vjp                                                               |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_registered_forward_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_index_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_prepared_fresh_gradients                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_prepared_saved_tensor_hook_layout                                 |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_select_supplied_gradient                                          |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_select_scatter_preserves_native_layout                            |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_forward_preserves_storage_layout                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_output_inplace_mutation_then_backward                             |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_dense_fused_forward_with_strided_source                           |      1 |      0 |       0 |        1 |
| tests/test_select_scatter_backward.py                             | test_select_plan_cache_is_bounded                                      |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                | test_silu                                                              |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                | test_silu_edge_cases                                                   |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                | test_silu_forward_backward_edge                                        |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                | test_silu_                                                             |      1 |      0 |       0 |        1 |
| tests/test_silu.py                                                | test_silu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d                                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_projection                                    |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_out                                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_dispatch                                      |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_wide_tile_selection                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_unbatched                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_negative_padding                              |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_non_square_geometry                           |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_strided_input                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_channels_last                                 |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_symint_pair                                   |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_dilated2d.py                                 | test_slow_conv_dilated2d_error_message                                 |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py                           | test_soft_margin_loss_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                            | test_sparse_bsc_tensor_unsafe                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                            | test_sparse_bsc_tensor_unsafe_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py                            | test_sparse_bsc_tensor_unsafe_skips_index_validation                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                            | test_sparse_csr_tensor_unsafe                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                            | test_sparse_csr_tensor_unsafe_hybrid                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                            | test_sparse_csr_tensor_unsafe_skips_index_validation                   |      1 |      0 |       0 |        1 |
| tests/test_special_airy_ai_backward.py                            | test_special_airy_ai_nondifferentiable                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_predictor_dependency_failure_is_shared_across_models              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_predictor_preflight_initializes_once_under_concurrency            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_missing_fused_model_keeps_unfused_model_enabled                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_ascend_sharing_is_opt_in_per_tuner                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_native_model_miss_does_not_disable_shared_lookup                  |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_libtuner_sharing_option_separates_best_config_cache               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_failure_isolates_platform_dtype_and_recovery                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_identity_discovery_failure_recovers_without_stale_state           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_direct_tuner_retry_bypasses_best_config_cache                     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                      | test_dispatch_switches_only_for_current_model                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_preserves_base_and_overlays_children    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_rejects_duplicate_children              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_rejects_unexpected_new_identity         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                    | test_assemble_platform_package_rejects_unexpected_final_identity       |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_complex_dtypes                                            |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_conjugate_bit_input                                       |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                             | test_adjoint_dispatch_stability                                        |      0 |      0 |       1 |        1 |
| tests/test_attention_mask_broadcast.py                            | test_attention_mask_broadcast                                          |      0 |      0 |       1 |        1 |
| tests/test_attention_mask_broadcast.py                            | test_attention_mask_broadcast_graph                                    |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_zero_backward_cached_launch_uses_forward_stream                   |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_bernoulli_tensor_backward_cached_stream                           |      0 |      0 |       1 |        1 |
| tests/test_bernoulli_backward_.py                                 | test_tensor_probability_double                                         |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8                                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_graph_replay                                             |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_einsum_graph_full_range                                  |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_mthreads_bmm_w8a8_channel_dispatch                                |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_bmm_w8a8_rejects_mixed_fp8_int8                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_keyword_config                                   |      0 |      0 |       1 |        1 |
| tests/test_bmm_w8a8.py                                            | test_channel_int8_bmm_input_contract                                   |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d_fp16_input_weight_same_shape                     |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose3d.py                                    | test_conv_transpose3d_fp16_unaligned_input                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                                | test_copy_singleton_nonunit_stride                                     |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                                | test_copy_inplace_float8_e8m0fnu                                       |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                                | test_copy_inplace_float8_e8m0fnu_to_float32                            |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                                | test_copy_functional_float8                                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator                                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_identity                              |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_out                                   |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_non_contiguous                        |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_fp64_precision                        |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_out_resizes                           |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_out_non_contiguous                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                         | test_cudnn_affine_grid_generator_out_rejects                           |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                              | test_dstack_mixed_real_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_hygon_alignment                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_large_float64                                       |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_mthreads_launch                                     |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_iluvatar_max                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                       | test_embedding_bag_iluvatar_masked_indices                             |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_flat                                       |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_shapes                                     |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout_backward.py                              | test_fused_dropout_backward_non_contiguous                             |      0 |      0 |       1 |        1 |
| tests/test_heaviside_.py                                          | test_heaviside__unsupported_dtype                                      |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_int32_wide_bound                                        |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_inplace_rejects_expanded_destination                    |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_bf16_repeated_exact_sum                                 |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_bf16_high_precision_reference                           |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_alias_byte_ranges                                       |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_empty_validates_alpha                                   |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_layout_contract                                         |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_empty_contract                                          |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_rejects_invalid_metadata                                |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_scalar_contract                                         |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_alias_contract                                          |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_lazy_negative_values                                    |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_lazy_negative_index                                     |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_inplace_alias_views                                     |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_revalidates_mutated_index                               |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_rejects_device_mismatch                                 |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_large_source_address                                    |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_bf16_preserves_fp32_alpha                               |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_fp16_rejects_finite_alpha_overflow                      |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty             |      0 |      0 |       1 |        1 |
| tests/test_index_add.py                                           | test_index_add_singleton_noncanonical_stride                           |      0 |      0 |       1 |        1 |
| tests/test_less_.py                                               | test_less__fp8_rejected                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum                                                    |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_dtype_and_public_api                               |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_integer_input_with_float_dtype                     |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_complex                                            |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_empty                                              |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_noncontiguous                                      |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_scalar                                             |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_special_values                                     |      0 |      0 |       1 |        1 |
| tests/test_linalg__powsum.py                                      | test_linalg__powsum_invalid_dim                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_2d                                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_2d_keepdim                                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_batch                                                             |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_batch_nondefault_dim                                              |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_dtype_param                                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                  | test_large                                                             |      0 |      0 |       1 |        1 |
| tests/test_minimum.py                                             | test_minimum_backward_device_guard                                     |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_mm_w8a8_int8                                                      |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_mm_w8a8_int8_updates                                              |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_mm_w8a8_int8_empty                                                |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_mm_w8a8_int8_reject_float                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_scaled_bias                                                       |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_scaled_graph_bias_updates                                         |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_scaled_validation                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8_int8.py                                        | test_scaled_unaligned_weight                                           |      0 |      0 |       1 |        1 |
| tests/test_multi_margin_loss.py                                   | test_multi_margin_loss_hygon_reduced_routes                            |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_nan_to_num_fp64_preserves_large_finite_and_tiny_gradients         |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_backward.py                                 | test_nan_to_num_complex_autograd_matches_native_rejection              |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_forward_backward.py                         | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_norm_backward.py                                       | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_shapes                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dtypes                                                |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_dst_types                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_scale_alg                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_block_sizes                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_batched_input                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_correctness_boundary_blocks                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_scale_shape                                                       |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_should_use_triton_returns_bool                                    |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_pick_rows_valid                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_reuse                                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_repr                                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_plan_shape_mismatch_raises                                        |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_dst_type_raises                                           |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_scale_alg_raises                                          |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_block_size_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_round_mode_raises                                         |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_invalid_axis_raises                                               |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_1d_input_raises                                                   |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_non_contiguous_input                                              |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e4m3                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_dtype_fp8_e5m2                                             |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_shape                                                      |      0 |      0 |       1 |        1 |
| tests/test_npu_dynamic_mx_quant.py                                | test_output_device                                                     |      0 |      0 |       1 |        1 |
| tests/test_ormqr_backward.py                                      | test_nondefault_stream                                                 |      0 |      0 |       1 |        1 |
| tests/test_pairwise_distance.py                                   | test_pairwise_distance_fp64                                            |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_complex                                                     |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_complex_strided_copy_path                                   |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_lazy_conj_bit_kept_on_view_path                             |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_strided_offset_lazy_bits                                    |      0 |      0 |       1 |        1 |
| tests/test_ravel.py                                               | test_ravel_bfloat16_lazy_neg_copy                                      |      0 |      0 |       1 |        1 |
| tests/test_resize_as.py                                           | test_resize_as_spec_fp8                                                |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu                                                          |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_direct_wrapper                                           |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_direct_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_rnn_relu.py                                            | test_rnn_relu_large_hidden                                             |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_tensor                                              |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_scalar                                              |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_noncontiguous                                       |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_rsub.py                                                | test_rsub_backward_mixed_dtype_broadcast                               |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare      |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py           | test_kunlunxin_flash_negative_tail                                     |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                             | test_prepared_current_stream_and_hooks                                 |      0 |      0 |       1 |        1 |
| tests/test_select_scatter_backward.py                             | test_select_scatter_operand_device_guard                               |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_forward_contract                                       |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_grid_balance_shapes                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_empty                                                  |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_special_values                                         |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_noncontiguous_uses_common_fallback                     |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_public_path_record                                     |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_inplace_keeps_alias                                    |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_direct_backward_stays_common                           |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_registrar_scope                                        |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_supported_contiguous_uses_single_route                 |      0 |      0 |       1 |        1 |
| tests/test_silu.py                                                | test_metax_silu_large_noncontiguous_uses_generic_fallback              |      0 |      0 |       1 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                            | test_sparse_csr_tensor_unsafe_dtype                                    |      0 |      0 |       1 |        1 |
| tests/test_fix.py                                                 | test_fix_special_values                                                |      0 |      1 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_infinite_values                                               |      0 |      1 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix_noncontiguous                                                 |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                        |    476 |      3 |     163 |      642 |
|                  filepath                   |                          function                          | passed | skipped | SUBTOTAL |
| ------------------------------------------- | ---------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_erfinv.py                | test_special_erfinv                                        |      1 |       0 |        1 |
| tests/test_special_erfinv.py                | test_special_erfinv_out                                    |      1 |       0 |        1 |
| tests/test_special_erfinv.py                | test_special_erfinv_                                       |      1 |       0 |        1 |
| tests/test_special_i1e.py                   | test_special_i1e                                           |      1 |       0 |        1 |
| tests/test_special_i1e.py                   | test_special_i1e_out                                       |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py    | test_special_modified_bessel_i0                            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i0.py    | test_special_modified_bessel_i0_out                        |      1 |       0 |        1 |
| tests/test_special_softmax.py               | test_special_softmax                                       |      1 |       0 |        1 |
| tests/test_special_softmax.py               | test_special_softmax_with_dtype                            |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py          | test_config_round_trip                                     |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py          | test_benchmark_round_trip                                  |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py          | test_reload_existing_db_via_automap                        |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py          | test_blob_mode_round_trip                                  |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py           | test_standard_gamma_grad                                   |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py           | test_standard_gamma_grad_near_mode                         |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py           | test_standard_gamma_grad_away_from_mode                    |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py           | test_standard_gamma_grad_small_output                      |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py           | test_standard_gamma_grad_mismatched_dtype_raises           |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py           | test_standard_gamma_grad_integer_dtype_raises              |      1 |       0 |        1 |
| tests/test_sum_to_size.py                   | test_sum_to_size                                           |      1 |       0 |        1 |
| tests/test_sum_to_size.py                   | test_sum_to_size_extreme                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim                                        |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_dtypes                                 |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_none                                   |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_noncontiguous                          |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_out                                    |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d                                           |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_kernel_padding_stride                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_without_bias                              |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_default_bias                              |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_int_kernel_and_defaults                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_empty                                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_noncontiguous_input                       |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_does_not_mutate_operands                  |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_unsupported_dtype                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_non_tensor_weight                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_rank3_weight                      |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                   | test_thnn_conv2d_rejects_cin_mismatch                      |      1 |       0 |        1 |
| tests/test_topk.py                          | test_topk_radix_tle_config_uses_large_fp32_shape_heuristic |      1 |       0 |        1 |
| tests/test_topk.py                          | test_topk_ascend_dsa                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_basic                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_with_reduction                              |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_broadcast                                   |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_large_reduction                             |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_out                                         |      1 |       0 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_regressions                        |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw                 |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw_with_offset     |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw_edge_cases      |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py  | test_accuracy_underscore_sobol_engine_draw_large           |      1 |       0 |        1 |
| tests/test_unique_consecutive.py            | test_accuracy_unique_consecutive                           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py            | test_upsample_bicubic2d                                    |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d_boundaries                          |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d_backward                            |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d_backward_bfloat16_cancellation      |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py | test_upsample_trilinear3d_backward                         |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like                                            |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_launch_core_dim_limit                      |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_factory_capped_grid_exact                  |      1 |       0 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_ascend_review_options                      |      1 |       0 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_large                                  |      0 |       1 |        1 |
| tests/test_take_along_dim.py                | test_take_along_dim_large_transposed                       |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk                                                  |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk_3d_lastdim                                       |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk_non_contiguous_input                             |      0 |       1 |        1 |
| tests/test_topk.py                          | test_topk_radix_tle_large_fp32_k256_correctness            |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_basic                              |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_reduction                          |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_expand_broadcast                   |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_expand_rounding                    |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_noncontiguous_and_selective        |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_registered_dispatch                |      0 |       1 |        1 |
| tests/test_trilinear.py                     | test_trilinear_backward_fused_kernel_count                 |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py             | test_upsample_linear1d                                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_dtype_mapping              |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_values                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_noncontiguous              |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_transposed                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_high_rank_noncontiguous    |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_expanded                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_storage_offset             |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_1d_strided                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_independent_storage        |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_conj                       |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_empty                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_zero_dim                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py             | test_accuracy_view_as_real_copy_error_paths                |      0 |       1 |        1 |
| tests/test_zeros_like.py                    | test_zeros_like_capped_grid_covers_all_tiles               |      0 |       1 |        1 |
| TOTAL                                       |                                                            |     60 |      29 |       89 |
