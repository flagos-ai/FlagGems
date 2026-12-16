|                             filepath                             |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py                            | test_bool_out_input_generation_and_case_identity                        |      1 |      0 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                            | test_reference_only_uses_bool_out                                       |      1 |      0 |       0 |        1 |
| tests/test_Concat.py                                             | test_Concat                                                             |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                        | test__pin_memory                                                        |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                        | test__pin_memory_registered_on_cpu_key                                  |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                                       | test_underscore_weight_norm                                             |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                                | test_accuracy_adaptive_avg_pool1d_forward                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                       | test_adaptive_max_pool3d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                           | test_addcdiv_                                                           |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_real_dtypes                                                |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_0d                                                         |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_1d_matches_native_error                                    |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_mutation_through_view                                      |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_matches_native_view_table                                  |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_diagnostics_parity                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax                                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_accuracy_aminmax_no_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_zero                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_inf                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_int                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test__aminmax_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_nan                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_out_resizes_and_aliases                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_out_rejects_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_underscore_aminmax_empty_matches_aten                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_coordinate_view                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_no_dim_strided                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_ties                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_zero_ties_in_tail                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_selective_gradient                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_registered_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_noncontiguous_and_nan                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                             | test_arccos                                                             |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                             | test_arccos_                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                             | test_arccos_byte_promote                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                             | test_arccos__integer_rejects                                            |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                             | test_argmin                                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                     | test_atan2_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                     | test_atan2_backward_singular                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                     | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                     | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                     | test_atan2_backward_bf16_broadcast_rounding                             |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                         | test_avg_pool2d                                                         |      1 |      0 |       0 |        1 |
| tests/test_avg_pool2d.py                                         | test_avg_pool2d_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_stats.py                                   | test_batch_norm_stats                                                   |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                      | test_binary_cross_entropy_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_backward.py                      | test_binary_cross_entropy_backward_weighted                             |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                        | test_bitwise_not                                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                        | test_bitwise_not_                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                 | test_bitwise_xor_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                 | test_bitwise_xor_tensor_extremes                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                 | test_bitwise_xor_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                 | test_bitwise_xor_tensor__extremes                                       |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_cpu                                                    |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                      | test_cdist_forward                                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve                                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_larger_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_rhs_boundaries                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_upper                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_transpose_contiguous_factor                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_blocked_single_rhs                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_ascend_batched_small_lower_single_rhs               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_ascend_blocked_single_rhs_conditioned               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_fp32_blocked_upper                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_fp32_blocked_lower                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_batch                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_broadcast_batch                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_noncontiguous_inputs                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_scaled_inputs                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_conditioned_matrix                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_direct                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_out_resizes_for_broadcast_result                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_out_noncontiguous_and_alias                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_out_rejects_incompatible_dtype                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_out_rejects_different_device                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_empty_input                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_invalid_inputs                                      |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone                                                              |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_non_contiguous_values                                        |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_autograd_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_clone.py                                              | test_clone_ascend_large_shapes                                          |      1 |      0 |       0 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_rejects_real_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d_padding                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv1d.py                                             | test_conv1d_dilation                                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_rejects_triplet_hyperparameters                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_same_dtype                                            |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_dtype_fallback                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_mixed_dtype_triton                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_same_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_broadcast                                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_contiguous_boundaries_exact                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_empty_exact                                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_noncontiguous_source_exact                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_noncontiguous_destination_exact                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_dtype_conversion_matches_cpu                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_broadcast_sources_exact                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_unaligned_storage_offset_exact                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_preserves_special_values_exact                                |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_across_devices_exact                                          |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_across_devices_is_refused_when_re_entered                     |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_identical_alias_is_a_no_op                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_shapes_exact                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_strided_template_exact                             |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_functional_cross_dtype_exact                                  |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_splits_when_wider_than_pointwise_can_index                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_flat_grid_never_exceeds_core_dim                                   |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_capped_grid_covers_every_tile                                 |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_flat_kernel_offset_widths_agree                                    |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_real_large_input_exact                                        |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_lazy_bits                                       |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_overlap                                         |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_lazy_same_storage                               |      1 |      0 |       0 |        1 |
| tests/test_copy.py                                               | test_copy_ascend_review_component_capped_offsets                        |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                              | test_cosine_embedding_loss                                              |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin                                                             |      1 |      0 |       0 |        1 |
| tests/test_cummin.py                                             | test_cummin_with_nan                                                    |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_sparse_coo                                               |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_sparse_compressed                                        |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_matches_reference_table                                  |      1 |      0 |       0 |        1 |
| tests/test_dense_dim.py                                          | test_dense_dim_disjoint_from_native_neighbors                           |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_autograd                                 |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_misaligned_storage_offset                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_identical_dims_raise                     |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_empty_diagonal                           |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                          | test_diagonal_scatter_backward_use_gems_entry                           |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange                                                |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange_multi_dim                                      |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy_dim_arange_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                         | test_accuracy__dim_arange_error_behavior                                |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack                                                             |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_int_bool                                                    |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_zero_sized                                                  |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_element_order                                               |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_non_contiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_nan_inf                                                     |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_dtype_promotion                                       |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_mismatched_shapes                                   |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_empty_list                                          |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_rejects_non_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_dstack.py                                             | test_dstack_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag                                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_forward_only                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_bag                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_single_index                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_strided_weighted                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mixed_indices_negative_padding                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_native_abi                                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_ascend_short_bags                                    |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_nonfinite_and_ties                                   |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_empty_table                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_values                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_after_warmup                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_invalid_metadata                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default                                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_default_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_enable                                                             |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_enable_with_exclude                                                |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable                                                        |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable_with_yaml                                              |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                         | test_only_enable_default                                                |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_special_exp2                                                       |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                               | test_exp2_                                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py | test_fake_quantize_learnable_per_tensor_affine_backward_clamped         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout_                                             |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__identity                                    |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__p_one_special_values                        |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__empty_returns_input                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__invalid_probability                         |      1 |      0 |       0 |        1 |
| tests/test_feature_alpha_dropout_.py                             | test_feature_alpha_dropout__requires_two_dimensions                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_dim_sweep                                 |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_cpu_oracle                                |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_saved_state_arithmetic_range              |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_empty_gems_cpu_oracle                     |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward                        |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_efficient_attention_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_efficient_attention_backward                    |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_flash_attention_backward                        |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin                                                               |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward_nan_tie_and_strided                                  |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_backward_single_input_and_dispatch                            |      1 |      0 |       0 |        1 |
| tests/test_fmin.py                                               | test_fmin_nan_forward                                                   |      1 |      0 |       0 |        1 |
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
| tests/test_gelu.py                                               | test_gelu                                                               |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_                                                              |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_ascend_config                                                 |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_tile_boundaries                                               |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_finite_edge_accuracy                                          |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_layout_and_storage                                            |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_public_api_accuracy                                           |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_forward_backward_against_autograd                             |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                               | test_gelu_more_than_65535_tiles                                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                           | test_grid_sampler_3d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor_                                                         |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__byte                                                    |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__float_range                                             |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__int_range                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__small_shapes_float                                      |      1 |      0 |       0 |        1 |
| tests/test_gt_tensor_.py                                         | test_gt_tensor__same_value_extremes                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_explicit                                                  |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_explicit                                              |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_hardtanh.py                                           | test_hardtanh_out_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                              | test_accuracy_histc                                                     |      1 |      0 |       0 |        1 |
| tests/test_histc.py                                              | test_accuracy_histc_with_range                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac                                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_x_zero                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_a_one                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_boundary_large_x                                           |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_asym                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_asym_large                                         |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_inf_nan                                                    |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_extreme_ratios                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_large_a_small_x                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_series_cf_boundary                                         |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_asym_threshold                                             |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_large_a_moderate_x                                         |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_log_uniform                                                |      1 |      0 |       0 |        1 |
| tests/test_igammac.py                                            | test_igammac_composed_baseline_matches_torch                            |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy_                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                        | test_index_copy_int32_dim0_views                                        |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner                                                              |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_1d_dot                                                       |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_matvec                                                       |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_empty_contraction                                            |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_2d                                                           |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_dtype_mismatch                                               |      1 |      0 |       0 |        1 |
| tests/test_inner.py                                              | test_inner_contraction_mismatch                                         |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                         | test_is_nonzero                                                         |      1 |      0 |       0 |        1 |
| tests/test_is_nonzero.py                                         | test_is_nonzero_exception                                               |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                           | test_isposinf                                                           |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                           | test_isposinf_int                                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_fp32_affine                                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_statistics                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_large_m                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_output_mask                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_from_forward                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal__byte                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal_.py                                        | test_less_equal_scalar__byte                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_single_element                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_uses_autograd_function                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_requires_grad_mode                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky_ex_backward.py                        | test_linalg_cholesky_ex_backward_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                                      | test_linalg_inv_ex_check_errors                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor_out                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor_zero_pivot                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_default_identity                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_well_separated_spectrum                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_rank_deficient                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonempty_zero_matrix                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_shapes                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_matches_adjoint                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_aah_svd_matches_hermitian              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tolerance_combinations                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_scalar_tolerance_types                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_float_tolerance                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_per_batch_tolerance                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_broadcast_tolerance                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_false                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_true                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_uses_lower_triangle          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_order_33                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_shapes                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_general_large_shapes                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_general_dense_low_rank                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_dense_low_rank               |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tensor_tolerance_out                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_float_tolerance_out             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_legacy_tensor_tolerance_out            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_device                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_out_wrong_shape_warns_and_resizes      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_fp64_rejected                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_no_native_fp64_k32                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_rejects_complex_tolerance              |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_slow_decay_spectrum             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonsquare_tail_energy                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_nonsquare_lowrank                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_strict_threshold             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_negative_tolerances                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_long_rectangular                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_deflated_spectrum            |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_ascend_shape_boundaries                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_hermitian_ignores_strict_upper_large   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_extreme_scales                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_mixed_magnitude_batch                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_empty_validates_tolerances             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_lower_left                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_upper_left                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_right                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_unitriangular                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_batched                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_batched_multiblock                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_grid_above_core_count                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_linalg_solve_triangular_out                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_large_n_f64                                                        |      1 |      0 |       0 |        1 |
| tests/test_log.py                                                | test_log                                                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_positive_definite                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_batch                                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_negative_and_singular                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_noncontiguous_and_exported_api                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_rejects_autograd                                            |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_errors                                                      |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                     | test_make_dual_copy                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                     | test_make_dual_copy_int                                                 |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                     | test_make_dual_copy_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                     | test_make_dual_copy_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                     | test_make_dual_copy_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                    | test_matmul_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                    | test_matmul_backward_self_only                                          |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                    | test_matmul_backward_other_only                                         |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm.py                                  | test_miopen_batch_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_miopen_batch_norm.py                                  | test_miopen_batch_norm_eval                                             |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                           | test_multiply                                                           |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                           | test_multiply_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_multiply.py                                           | test_multiply_low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                             | test_nansum_dim                                                         |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                             | test_nansum_dim_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                             | test_nansum_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_nansum.py                                             | test_nansum_edge                                                        |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_dispatch_and_compute                                               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_forward_and_backward_match_native_zero_sign_and_nan_bits           |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_backward_has_gradient_with_respect_to_incoming_gradient            |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_fake_tensor_never_reads_storage                                |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_direct_meta_metadata_and_gradient                              |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_without_block_pointer_api                                      |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                   | test_new_zeros_with_same_feature_meta_invalid_batch_dims                |      1 |      0 |       0 |        1 |
| tests/test_nonzero.py                                            | test_nonzero                                                            |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                                      | test_normed_cumsum                                                      |      1 |      0 |       0 |        1 |
| tests/test_normed_cumsum.py                                      | test_normed_cumsum_output_is_normalized                                 |      1 |      0 |       0 |        1 |
| tests/test_ones_like.py                                          | test_ones_like                                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_correctness                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_padding_value                                         |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_empty_error                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_large_batch_correctness                               |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_invalid_shape                                         |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_scalar_error                                          |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_noncontiguous_boundary                                |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_mixed_device_error                                    |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_zero_output                                           |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                    | test_pixel_unshuffle                                                    |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                    | test_pixel_unshuffle_out                                                |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_tensor_                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_tensor_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_pow.py                                                | test_pow_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_range.py                                              | test_range                                                              |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat                                                             |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_zero_repeat                                        |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_noncontiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                             | test_resize                                                             |      1 |      0 |       0 |        1 |
| tests/test_resize.py                                             | test_resize_                                                            |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                | test_rms_norm_w8a16_int8                                                |      1 |      0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                                | test_rms_norm_w8a16_int8_ragged_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_wrong_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out_dtype_mismatch_raises                         |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt                                                              |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_                                                             |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math                                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_gqa                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_empty_heads                      |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast    |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_empty_grid                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_invalid_gqa                      |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                     | test_select_scatter                                                     |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                     | test_select_scatter_with_self_overlapping_input                         |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                            | test_signbit                                                            |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                            | test_signbit_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_empty_batch                                                |      1 |      0 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_invalid_inputs                                             |      1 |      0 |       0 |        1 |
| tests/test_soft_margin_loss.py                                   | test_soft_margin_loss                                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_matches_native_autograd                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_needs_input_grad                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                           | test_sparse_csc_tensor_unsafe                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                           | test_sparse_csc_tensor_unsafe_hybrid                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                           | test_sparse_csc_tensor_unsafe_skips_index_validation                    |      1 |      0 |       0 |        1 |
| tests/test_special_airy_ai.py                                    | test_special_airy_ai                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_airy_ai.py                                    | test_special_airy_ai_out                                                |      1 |      0 |       0 |        1 |
| tests/test_special_entr.py                                       | test_special_entr                                                       |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                         | test_special_i1                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                         | test_special_i1_out                                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_predictor_dependency_failure_is_shared_across_models               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_predictor_preflight_initializes_once_under_concurrency             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_unbound_failure_lookup_does_not_resolve_tensor_dtypes              |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_missing_fused_model_keeps_unfused_model_enabled                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_failure_isolates_platform_dtype_and_recovery                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_identity_discovery_failure_recovers_without_stale_state            |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_direct_tuner_retry_bypasses_best_config_cache                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_auto_failure_identity.py                     | test_dispatch_switches_only_for_current_model                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                   | test_assemble_platform_package_preserves_base_and_overlays_children     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                   | test_assemble_platform_package_rejects_duplicate_children               |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                   | test_assemble_platform_package_rejects_unexpected_new_identity          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_package.py                                   | test_assemble_platform_package_rejects_unexpected_final_identity        |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_complex_dtypes                                             |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_conjugate_bit_input                                        |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                            | test_adjoint_dispatch_stability                                         |      0 |      0 |       1 |        1 |
| tests/test_aminmax.py                                            | test_aminmax_backward_single_kernel                                     |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double                                                        |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_strided                                                |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_special_values                                         |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_integer_limits                                         |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_autograd                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_complex                                                |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_negative_view                                          |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                        | test_cast_Double_sparse                                                 |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_small_gather_single_rhs                             |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_fp64_blocked                                        |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex                                             |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_noncontiguous                               |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_broadcast                                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_small_gather_conditioned                    |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_blocked                                     |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_blocked_conditioned                         |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_lazy_conjugate_upper                        |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_complex_lazy_conjugate_with_all_gems                |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                     | test_cholesky_solve_out_safe_dtype_cast                                 |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                              | test_clone_preserve_format_layout                                       |      0 |      0 |       1 |        1 |
| tests/test_clone.py                                              | test_clone_under_torch_compile                                          |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_broadcast                                         |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward                                                   |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_matches_parts                                     |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_reduces_parts                                     |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_noncontiguous_grad                                |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_permuted_3d                                       |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_empty                                             |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_no_shared_storage                                 |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_conjugated_grad                                   |      0 |      0 |       1 |        1 |
| tests/test_complex_backward.py                                   | test_complex_backward_rejects_invalid_broadcast                         |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_supported                                |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_accuracy_conv_transpose2d_extended_parameters                      |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_groups_raise                              |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_invalid_arguments_raise                           |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unsupported_dtype_raise                           |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_unbatched_3d_matches_pytorch                      |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                                   | test_conv_transpose2d_noncontiguous_tensors_match_pytorch               |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_singleton_nonunit_stride                                      |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_float8_e8m0fnu                                        |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_inplace_float8_e8m0fnu_to_float32                             |      0 |      0 |       1 |        1 |
| tests/test_copy.py                                               | test_copy_functional_float8                                             |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator                                        |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_identity                               |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out                                    |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_non_contiguous                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_fp64_precision                         |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_resizes                            |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_non_contiguous                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_affine_grid_generator.py                        | test_cudnn_affine_grid_generator_out_rejects                            |      0 |      0 |       1 |        1 |
| tests/test_dstack.py                                             | test_dstack_mixed_real_complex                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_hygon_alignment                                      |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_large_float64                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_mthreads_launch                                      |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_max                                         |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag.py                                      | test_embedding_bag_iluvatar_masked_indices                              |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_flash_attention_backward_native_dropout                            |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                           | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq     |      0 |      0 |       1 |        1 |
| tests/test_hygon_remainder_signed_divisors.py                    | test_hygon_remainder_signed_divisors                                    |      0 |      0 |       1 |        1 |
| tests/test_isposinf.py                                           | test_isposinf_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_mthreads_outlier_mean                            |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_backward_mthreads_vendor_dispatch                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_statistics_dtype_matches_aten                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_contract                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_strides                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_special_values                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_real_shape                                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_errors                                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_exact_segments                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_core_shapes                                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layernorm_large_normalized_extents                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_saved_statistics_backward                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_native_layer_norm_fp32_statistics                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_nvidia_paths                                            |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_fp32_affine_noncontiguous                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                         | test_layer_norm_empty_rows                                              |      0 |      0 |       1 |        1 |
| tests/test_linalg_lu_factor.py                                   | test_linalg_lu_factor_zero_pivot_no_pivot_dense                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_float64_preserves_small_singular_value |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_float64_tolerance_precision            |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_official_dtype_contract                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_tolerance_precision                    |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_fp64_critical_spectrum                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_ignores_strict_upper   |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_deflated               |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_extreme_scales         |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_critical_spectrum      |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_batched                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_rank.py                                 | test_accuracy_linalg_matrix_rank_large_hermitian_repeatable             |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_residual_f64                                                       |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                            | test_no_tle_fallback                                                    |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4                                        |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4_nonfinite                              |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4_stable_lu                              |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                             | test_logdet_fp64_large_batch_4x4_pathological                           |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                             | test_logdet_rejects_complex                                             |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                     | test_make_dual_copy_complex                                             |      0 |      0 |       1 |        1 |
| tests/test_multiply.py                                           | test_multiply_low_precision_fp8                                         |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                       | test_nondefault_stream                                                  |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                       | test_neg_graph_operator_registration                                    |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                       | test_neg_compiled_cuda_graph_replays_new_values                         |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                       | test_neg_nan_payloads_and_signaling_bits                                |      0 |      0 |       1 |        1 |
| tests/test_repeat.py                                             | test_repeat_backward_single_kernel                                      |      0 |      0 |       1 |        1 |
| tests/test_rsqrt.py                                              | test_rsqrt_backward_single_kernel                                       |      0 |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_flaggems_sdpa_math_dispatch_gqa                                    |      0 |      0 |       1 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_complex                                                    |      0 |      0 |       1 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_large                                                      |      0 |      0 |       1 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_large_1025                                                 |      0 |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_single_kernel_attribution                    |      0 |      0 |       1 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                           | test_sparse_csc_tensor_unsafe_dtype                                     |      0 |      0 |       1 |        1 |
| tests/test_log_normal_backward_.py                               | test_log_normal_backward_                                               |      0 |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                               | test_log_normal_backward_params                                         |      0 |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                               | test_log_normal_backward_non_contiguous                                 |      0 |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                               | test_log_normal_backward_empty                                          |      0 |      1 |       0 |        1 |
| tests/test_log_normal_backward_.py                               | test_log_normal_backward_direct                                         |      0 |      1 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_tiny_nonzero_pivots                                         |      0 |      1 |       0 |        1 |
| tests/test_logdet.py                                             | test_logdet_empty                                                       |      0 |      1 |       0 |        1 |
| tests/test_logspace.py                                           | test_logspace                                                           |      0 |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                         | test_max_pool2d_with_indices                                            |      0 |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                         | test_max_pool2d_backward                                                |      0 |      1 |       0 |        1 |
| tests/test_max_pool2d.py                                         | test_max_pool2d_with_indices_backward                                   |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode                                                               |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_repeated_values                                               |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_byte_boundaries                                               |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_run_boundaries                                                |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_adjacent_values                                               |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_many_rows                                                     |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_histogram_launch_boundary                                     |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_byte_histogram_launch_boundary                                |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_small_rows_launch_boundary                                    |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_histogram16_batch_boundary                                    |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_large_radix_launch_boundary                                   |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                               | test_mode_ascend_dispatch                                               |      0 |      1 |       0 |        1 |
| tests/test_multiply.py                                           | test_multiply_scalar_low_precision                                      |      0 |      1 |       0 |        1 |
| tests/test_nansum.py                                             | test_nansum                                                             |      0 |      1 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_negative_contiguous_gradients_with_storage_offsets                 |      0 |      1 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_compile_forward_and_backward                                   |      0 |      1 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_functionalization_preserves_inplace_update                     |      0 |      1 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_compile_inplace_preserves_values_and_gradient                  |      0 |      1 |       0 |        1 |
| tests/test_neg_backward.py                                       | test_neg_graph_keeps_higher_order_gradient                              |      0 |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                     | test_nested_tensor_from_tensor_list                                     |      0 |      1 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                     | test_dispatch_reaches_gems_impl                                         |      0 |      1 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                   | test_new_zeros_with_same_feature_meta                                   |      0 |      1 |       0 |        1 |
| tests/test_ones_like.py                                          | test_ones_like_empty                                                    |      0 |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_high_rank_boundary                                    |      0 |      1 |       0 |        1 |
| tests/test_pad_sequence.py                                       | test_pad_sequence_mixed_dtype                                           |      0 |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                          | test_reflection_pad2d_backward                                          |      0 |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                          | test_reflection_pad2d_backward_3d                                       |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_csc                                               |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_bsc                                               |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_batched                                           |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out                                               |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out_non_contiguous                                |      0 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                                   | test_row_indices_copy_out_resize                                        |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa      |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_broadcast_heads                  |      0 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py                  | test_scaled_dot_product_attention_math_legacy_positional_scale          |      0 |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                                     | test_scaled_softmax_forward                                             |      0 |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                                     | test_scaled_softmax_backward                                            |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet                                                            |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_near_singular_scaled                                       |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_scaled_identity                                            |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_singular                                                   |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_1x1                                                        |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_empty_matrix                                               |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_multi_dim_batch                                            |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_non_contiguous                                             |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_nan_inf                                                    |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_backward                                                   |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_batched_backward                                           |      0 |      1 |       0 |        1 |
| tests/test_slogdet.py                                            | test_slogdet_identity                                                   |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_broadcast                                    |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_zero_scalars                                 |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_empty_pattern                                |      0 |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                              | test_sparse_addmm_backward_inference_unchanged                          |      0 |      1 |       0 |        1 |
| TOTAL                                                            |                                                                         |    446 |     65 |     125 |      636 |
|                       filepath                       |                          function                          | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ---------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_logsumexp.py                      | test_special_logsumexp                                     |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_multi_dim                           |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_single_element                      |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_large_values                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_negative_large_values               |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_all_negative_inf                    |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_zeros                               |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_extreme_mixed                       |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_config_round_trip                                     |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_benchmark_round_trip                                  |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_reload_existing_db_via_automap                        |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                   | test_blob_mode_round_trip                                  |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                    | test_standard_gamma_grad                                   |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                    | test_standard_gamma_grad_near_mode                         |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                    | test_standard_gamma_grad_away_from_mode                    |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                    | test_standard_gamma_grad_small_output                      |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                    | test_standard_gamma_grad_mismatched_dtype_raises           |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                    | test_standard_gamma_grad_integer_dtype_raises              |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims                                              |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_negative_dims                                |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_non_contiguous                               |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_scalar_and_empty                             |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_storage_offset_preserved                     |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_shares_storage                               |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_autograd                                     |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_invalid_dims                                 |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_fwd                                        |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_fwd_n1                                     |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_bwd                                        |      1 |       0 |        1 |
| tests/test_threshold_backward_.py                    | test_threshold_backward_                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_1d                                        |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_same_shape                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_dim                                       |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_non_contiguous                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_broadcasting                              |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mismatched_length                         |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_invalid_dim                               |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_empty_dim_skips_length_check              |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_zero_size                                 |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_mixed_dtype                               |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_y_broadcasting                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_pair_broadcasting                         |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_empty                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered                                |      1 |       0 |        1 |
| tests/test_trunc_divide.py                           | test_trunc_div                                             |      1 |       0 |        1 |
| tests/test_trunc_divide.py                           | test_trunc_divide_                                         |      1 |       0 |        1 |
| tests/test_trunc_divide.py                           | test_trunc_divide_scalar_scalar                            |      1 |       0 |        1 |
| tests/test_trunc_divide.py                           | test_trunc_divide_tensor_int                               |      1 |       0 |        1 |
| tests/test_trunc_divide.py                           | test_trunc_divide_tensor_scalar_int                        |      1 |       0 |        1 |
| tests/test_trunc_divide.py                           | test_trunc_div_scalar_tensor_int                           |      1 |       0 |        1 |
| tests/test_unique.py                                 | test_unique2                                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d.py                     | test_upsample_bicubic2d                                    |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                      | test_upsample_linear1d_boundaries                          |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                      | test_upsample_linear1d_backward                            |      1 |       0 |        1 |
| tests/test_upsample_linear1d.py                      | test_upsample_linear1d_backward_bfloat16_cancellation      |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py          | test_upsample_trilinear3d_backward                         |      1 |       0 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like                                            |      1 |       0 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_launch_core_dim_limit                      |      1 |       0 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_factory_capped_grid_exact                  |      1 |       0 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_ascend_review_options                      |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w                |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_n_out_of_range |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_fwd_vs_te                                  |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                             | test_te_rmsnorm_bwd_vs_te                                  |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_fp64                                      |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex                                   |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_complex_mixed                             |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward                                  |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_backward_single_point                     |      0 |       1 |        1 |
| tests/test_trapezoid.py                              | test_trapezoid_x_registered_complex                        |      0 |       1 |        1 |
| tests/test_upsample_linear1d.py                      | test_upsample_linear1d                                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy                            |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_dtype_mapping              |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_values                     |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_noncontiguous              |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_transposed                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_high_rank_noncontiguous    |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_expanded                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_storage_offset             |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_1d_strided                 |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_independent_storage        |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_conj                       |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_empty                      |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_zero_dim                   |      0 |       1 |        1 |
| tests/test_view_as_real_copy.py                      | test_accuracy_view_as_real_copy_error_paths                |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_capped_grid_covers_all_tiles               |      0 |       1 |        1 |
| TOTAL                                                |                                                            |     60 |      26 |       86 |
