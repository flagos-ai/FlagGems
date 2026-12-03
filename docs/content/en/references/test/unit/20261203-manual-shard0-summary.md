|                      filepath                      |                                 function                                 | passed | skipped | SUBTOTAL |
| -------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_hardswish_backward.py                   | test_hardswish_backward                                                  |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args                                     |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_invalid                             |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_dense_and_scalar                    |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_invalid_high_rank                   |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_values_nnz                          |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_singleton_uncoalesced_values        |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_strided_offset                      |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_error_across_tiles                  |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_index_dtype_message                 |      1 |       0 |        1 |
| tests/test_validate_sparse_coo_tensor_args.py      | test_validate_sparse_coo_tensor_args_dispatch                            |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                        | test_linalg_inv_ex                                                       |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                        | test_linalg_inv_ex_singular                                              |      1 |       0 |        1 |
| tests/test_linalg_inv_ex.py                        | test_linalg_inv_ex_check_errors                                          |      1 |       0 |        1 |
| tests/test_roll.py                                 | test_roll_single_dim                                                     |      1 |       0 |        1 |
| tests/test_roll.py                                 | test_roll_multi_dims                                                     |      1 |       0 |        1 |
| tests/test_roll.py                                 | test_roll_flatten                                                        |      1 |       0 |        1 |
| tests/test_roll.py                                 | test_roll_with_non_dense_input                                           |      1 |       0 |        1 |
| tests/test_special_ndtr.py                         | test_special_ndtr                                                        |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis                                                            |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_int_dtype                                                  |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_intlist_overload                                           |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_identity                                                   |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_result_aliases_input                                       |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_non_contiguous_input                                       |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_empty_tensor                                               |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_autograd                                                   |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_out_of_range                                               |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_destination_out_of_range                                   |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_length_mismatch                                            |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_repeated_axis                                              |      1 |       0 |        1 |
| tests/test_moveaxis.py                             | test_moveaxis_0d_out_of_range                                            |      1 |       0 |        1 |
| tests/test_logit_backward.py                       | test_logit_backward                                                      |      1 |       0 |        1 |
| tests/test_logit_backward.py                       | test_logit_backward_eps                                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test__linalg_eigvals                                                     |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test__linalg_eigvals_complex                                             |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test__linalg_eigvals_batched                                             |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test_linalg_eigvals                                                      |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test_linalg_eigvals_out                                                  |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test_linalg_eigvals_out_resize                                           |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test_linalg_eigvals_out_dtype_mismatch                                   |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test_linalg_eigvals_out_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_linalg_eigvals.py                       | test_linalg_eigvals_out_float64                                          |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_explicit_size                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_infer_size                                        |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_infer_size_trailing_empty_columns                 |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_aliases_values                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_rejects_dtype_mismatch                            |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_autograd_flows_into_values                        |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_infer_size_scans_past_the_grid_cap                |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor.py                    | test_sparse_csr_tensor_infer_size_falls_back_on_unreducible_inputs       |      1 |       0 |        1 |
| tests/test_glu_backward_jvp.py                     | test_glu_backward_jvp                                                    |      1 |       0 |        1 |
| tests/test_glu_backward_jvp.py                     | test_glu_backward_jvp_broadcast_dgrad                                    |      1 |       0 |        1 |
| tests/test_embedding_renorm_.py                    | test_embedding_renorm_                                                   |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler                                                  |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_non_contiguous                                   |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_nan_inf_grid                                     |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_special_values                                   |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_invalid_grid                                     |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_out                                              |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_out_resize                                       |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_out_strided                                      |      1 |       0 |        1 |
| tests/test_cudnn_grid_sampler.py                   | test_cudnn_grid_sampler_out_dtype_mismatch                               |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py     | test_binary_cross_entropy_with_logits                                    |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py     | test_binary_cross_entropy_with_logits_mean                               |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py     | test_binary_cross_entropy_with_logits_sum                                |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py     | test_binary_cross_entropy_with_logits_weight                             |      1 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py     | test_binary_cross_entropy_with_logits_pos_weight                         |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu                                              |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_dilation                                     |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_asymmetric                                   |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_3d                                           |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_1d                                           |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_no_bias                                      |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_bias_shapes                                  |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_boundary                                     |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_out                                          |      1 |       0 |        1 |
| tests/test_cudnn_convolution_relu.py               | test_cudnn_convolution_relu_out_no_bias                                  |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py        | test_special_legendre_polynomial_p                                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py        | test_special_legendre_polynomial_p_various_n                             |      1 |       0 |        1 |
| tests/test_prelu.py                                | test_prelu                                                               |      1 |       0 |        1 |
| tests/test_index_select_backward.py                | test_index_select_backward                                               |      1 |       0 |        1 |
| tests/test_index_select_backward.py                | test_index_select_backward_1d                                            |      1 |       0 |        1 |
| tests/test_functional_sym_constrain_range.py       | test_functional_sym_constrain_range                                      |      1 |       0 |        1 |
| tests/test_clamp_min.py                            | test_clamp_min                                                           |      1 |       0 |        1 |
| tests/test_clamp_min.py                            | test_clamp_min_                                                          |      1 |       0 |        1 |
| tests/test_zero.py                                 | test_zero                                                                |      1 |       0 |        1 |
| tests/test_zero.py                                 | test_zero_                                                               |      1 |       0 |        1 |
| tests/test_zero.py                                 | test_zero_out                                                            |      1 |       0 |        1 |
| tests/test_zero.py                                 | test_zero__non_contiguous_view                                           |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_rejects_unsupported_dtype             |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward                                       |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_optional_grads                        |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_end_to_end                            |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_reshaped_workspace                    |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_empty                                 |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_special_values                        |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward.py        | test_thnn_fused_lstm_cell_backward_requires_no_grad                      |      1 |       0 |        1 |
| tests/test_set_.py                                 | test_set_source_tensor                                                   |      1 |       0 |        1 |
| tests/test_set_.py                                 | test_set_source_tensor_storage_offset                                    |      1 |       0 |        1 |
| tests/test_set_.py                                 | test_set_default                                                         |      1 |       0 |        1 |
| tests/test_pad_enum.py                             | test__pad_enum_constant                                                  |      1 |       0 |        1 |
| tests/test_pad_enum.py                             | test__pad_enum_reflect                                                   |      1 |       0 |        1 |
| tests/test_pad_enum.py                             | test__pad_enum_replicate                                                 |      1 |       0 |        1 |
| tests/test_pad_enum.py                             | test__pad_enum_circular                                                  |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean                                                             |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_dim                                                         |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_multi_dim                                                   |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_dim_out                                                     |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_edge                                                        |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_empty_and_dtype                                             |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_zero_sized_free_dimensions                                  |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_real_input_complex_output                                   |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_dtype_downcast                                              |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_invalid_dims                                                |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_out_resizes_and_returns_out                                 |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_out_dtype_downcast                                          |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_out_rejects_explicit_dtype_mismatch                         |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_out_rejects_device_mismatch                                 |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_complex_input                                               |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_complex_and_autograd                                        |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_backward_all_nan_slice                                      |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_out_rejects_autograd                                        |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_complex_input_real_dtype                                    |      1 |       0 |        1 |
| tests/test_nanmean.py                              | test_nanmean_backward_dim                                                |      1 |       0 |        1 |
| tests/test_asinh.py                                | test_asinh                                                               |      1 |       0 |        1 |
| tests/test_asinh.py                                | test_asinh_various_sizes                                                 |      1 |       0 |        1 |
| tests/test_asinh.py                                | test_asinh_edge_cases                                                    |      1 |       0 |        1 |
| tests/test_asinh.py                                | test_asinh_empty_tensor                                                  |      1 |       0 |        1 |
| tests/test_asinh.py                                | test_accuracy_asinh_out                                                  |      1 |       0 |        1 |
| tests/test_asinh.py                                | test_asinh_                                                              |      1 |       0 |        1 |
| tests/test_diff.py                                 | test_diff                                                                |      1 |       0 |        1 |
| tests/test_diff.py                                 | test_diff_3d                                                             |      1 |       0 |        1 |
| tests/test_diff.py                                 | test_diff_prepend_append                                                 |      1 |       0 |        1 |
| tests/test_diff.py                                 | test_diff_second_order_rounding                                          |      1 |       0 |        1 |
| tests/test_greater_.py                             | test_greater_                                                            |      1 |       0 |        1 |
| tests/test_greater_.py                             | test_greater_fp64_precision                                              |      1 |       0 |        1 |
| tests/test_isin.py                                 | test_accuracy_isin                                                       |      1 |       0 |        1 |
| tests/test_isin.py                                 | test_accuracy_isin_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_isin.py                                 | test_accuracy_isin_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_matrix_exp.py                           | test_linalg_matrix_exp                                                   |      1 |       0 |        1 |
| tests/test_matrix_exp.py                           | test_linalg_matrix_exp_batch                                             |      1 |       0 |        1 |
| tests/test_matrix_exp.py                           | test_linalg_matrix_exp_identity                                          |      1 |       0 |        1 |
| tests/test_matrix_exp.py                           | test_linalg_matrix_exp_zero                                              |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py             | test_sparse_csc_tensor_unsafe                                            |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py             | test_sparse_csc_tensor_unsafe_hybrid                                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py             | test_sparse_csc_tensor_unsafe_dtype                                      |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py             | test_sparse_csc_tensor_unsafe_skips_index_validation                     |      1 |       0 |        1 |
| tests/test_binary_cross_entropy.py                 | test_binary_cross_entropy                                                |      1 |       0 |        1 |
| tests/test_binary_cross_entropy.py                 | test_binary_cross_entropy_weight                                         |      1 |       0 |        1 |
| tests/test_binary_cross_entropy.py                 | test_binary_cross_entropy_out                                            |      1 |       0 |        1 |
| tests/test_binary_cross_entropy.py                 | test_binary_cross_entropy_boundary                                       |      1 |       0 |        1 |
| tests/test_expm1.py                                | test_expm1                                                               |      1 |       0 |        1 |
| tests/test_expm1.py                                | test_expm1_backward                                                      |      1 |       0 |        1 |
| tests/test_expm1.py                                | test_expm1_backward_expanded_grad                                        |      1 |       0 |        1 |
| tests/test_expm1.py                                | test_expm1_                                                              |      1 |       0 |        1 |
| tests/test_expm1.py                                | test_expm1_out                                                           |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_posdim                                                |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_posdim_with_nan                                       |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_posdim_bool                                           |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_negdim                                                |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_negdim_with_nan                                       |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_negdim_bool                                           |      1 |       0 |        1 |
| tests/test_cummax_helper.py                        | test_cummax_helper_dim0                                                  |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                     | test_diagonal_scatter                                                    |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                     | test_diagonal_scatter_offset                                             |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                     | test_diagonal_scatter_negative_offset                                    |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                     | test_diagonal_scatter_non_last_dims                                      |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                     | test_diagonal_scatter_large_offset                                       |      1 |       0 |        1 |
| tests/test_diagonal_scatter.py                     | test_diagonal_scatter_non_square                                         |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                           | test_avg_pool1d                                                          |      1 |       0 |        1 |
| tests/test_avg_pool1d.py                           | test_avg_pool1d_default_stride                                           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_generic_and_cached_binding_agree                                    |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_current_tensors_and_unspecialized_values_are_not_frozen             |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_defaults_and_explicit_keyword_values_share_correct_plan             |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_unspecialized_integer_width_matches_generic                         |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_cached_binding_preserves_backend_tensor_specialization              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_custom_constexpr_uses_generic_fallback                              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_hooks_receive_current_arguments                                     |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_replaced_kernel_cache_entry_refreshes_launch_constants              |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_launch_plan_does_not_retain_input_tensors                           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_offline_benchmark_clear_also_releases_launch_plans                  |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_cached_binding_requires_explicit_opt_in                             |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_unsupported_triton_uses_generic_binding                             |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_disabled_binding_does_not_enter_fast_path                           |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_cold_launch_uses_generic_path                                       |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_cached_binding_preserves_custom_specialization_key                  |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_binding_plans_are_scoped_to_device                                  |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py              | test_mode_change_clears_cached_binding_plans                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_basic                                                    |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_default_args                                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_negative_start_end                                       |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_step                                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_edge_cases                                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_negative_dim                                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_int_dtype                                                |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_all_dtypes                                               |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_float8_bitwise                                           |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_complex                                                  |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_lazy_conj_neg                                            |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_non_contiguous_input                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_invalid_args                                             |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out                                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_vs_aten_all_dtypes                                   |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_mismatched_size                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_dtype_mismatch                                       |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_device_mismatch                                      |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_overlapping                                          |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_internal_overlap                                     |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_out_non_contiguous_input                                 |      1 |       0 |        1 |
| tests/test_slice_copy.py                           | test_slice_copy_int64_index                                              |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                  | test_linalg_lu_factor_ex                                                 |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                  | test_linalg_lu_factor_ex_check_errors                                    |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                  | test_linalg_lu_factor_ex_singular                                        |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                  | test_linalg_lu_factor_ex_zero_pivot                                      |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                  | test_linalg_lu_factor_ex_check_errors_raises                             |      1 |       0 |        1 |
| tests/test_linalg_lu_factor_ex.py                  | test_linalg_lu_factor_ex_out                                             |      1 |       0 |        1 |
| tests/test_fft.py                                  | test_fft                                                                 |      1 |       0 |        1 |
| tests/test_conv3d.py                               | test_conv3d                                                              |      1 |       0 |        1 |
| tests/test_conv3d.py                               | test_conv3d_padding                                                      |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_values                                                          |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_tile_config                                                     |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_element_order                                                   |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_strided_input                                                   |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_mixed_dtype                                                     |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_backward                                                        |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_special_values                                                  |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_invalid_rank                                                    |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_unsupported_dtype                                               |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_out                                                             |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_invalid_out                                                     |      1 |       0 |        1 |
| tests/test_ger.py                                  | test_ger_non_tensor_operand                                              |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py           | test_replication_pad1d_backward                                          |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py           | test_replication_pad1d_backward_grad_output_dtype_mismatch               |      1 |       0 |        1 |
| tests/test_replication_pad1d_backward.py           | test_replication_pad1d_backward_grad_input_takes_input_options           |      1 |       0 |        1 |
| tests/test_mm.py                                   | test_mm                                                                  |      1 |       0 |        1 |
| tests/test_mm.py                                   | test_mm_broadcast_stride_zero                                            |      1 |       0 |        1 |
| tests/test_mm.py                                   | test_mm_out_vllm_tma_column_major_weight                                 |      1 |       0 |        1 |
| tests/test_mm.py                                   | test_mm_self_transpose                                                   |      1 |       0 |        1 |
| tests/test_mm.py                                   | test_mm_out_self_transpose                                               |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse                                                            |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_rcond                                                      |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_batch_above_cuda_grid_y_limit                              |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_empty                                                      |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_rcond_and_rank_deficiency                                  |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_nonfinite                                                  |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_invalid_input                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_autograd                                                   |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_large_multitile_and_moore_penrose                          |      1 |       0 |        1 |
| tests/test_pinverse.py                             | test_pinverse_non_diagonal_difficult_inputs                              |      1 |       0 |        1 |
| tests/test_histogram.py                            | test_accuracy_histogram_bin_ct                                           |      1 |       0 |        1 |
| tests/test_histogram.py                            | test_accuracy_histogram_bin_ct_with_range                                |      1 |       0 |        1 |
| tests/test_histogram.py                            | test_accuracy_histogram_bin_ct_with_weight                               |      1 |       0 |        1 |
| tests/test_histogram.py                            | test_accuracy_histogram_bin_ct_with_density                              |      1 |       0 |        1 |
| tests/test_histogram.py                            | test_accuracy_histogram_bins_tensor                                      |      1 |       0 |        1 |
| tests/test_histogram.py                            | test_accuracy_histogram_bins_tensor_nonuniform                           |      1 |       0 |        1 |
| tests/test_safe_softmax.py                         | test_safe_softmax                                                        |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_special_x                             |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_n_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_x_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_scalar_float64_precision              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_out                                   |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py        | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |       0 |        1 |
| tests/test_bf16_paged_mqa_logits.py                | test_bf16_paged_mqa_logits                                               |      1 |       0 |        1 |
| tests/test_bf16_paged_mqa_logits.py                | test_bf16_paged_mqa_logits_variable_ctx                                  |      1 |       0 |        1 |
| tests/test_clone.py                                | test_clone                                                               |      1 |       0 |        1 |
| tests/test_clone.py                                | test_clone_preserve_format_layout                                        |      1 |       0 |        1 |
| tests/test_clone.py                                | test_clone_non_contiguous_values                                         |      1 |       0 |        1 |
| tests/test_clone.py                                | test_clone_autograd                                                      |      1 |       0 |        1 |
| tests/test_clone.py                                | test_clone_autograd_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_clone.py                                | test_clone_under_torch_compile                                           |      1 |       0 |        1 |
| tests/test_dirichlet_grad.py                       | test_dirichlet_grad                                                      |      1 |       0 |        1 |
| tests/test_special_i0.py                           | test_special_i0                                                          |      1 |       0 |        1 |
| tests/test_special_i0.py                           | test_special_i0_out                                                      |      1 |       0 |        1 |
| tests/test_sinh.py                                 | test_sinh                                                                |      1 |       0 |        1 |
| tests/test_sinh.py                                 | test_sinh_large_values                                                   |      1 |       0 |        1 |
| tests/test_sinh.py                                 | test_sinh_                                                               |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T                                                             |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_shares_storage                                              |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_low_rank_distinct_object                                    |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_noncontiguous                                               |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_strided_and_expanded                                        |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_lazy_conj_bit_forwarded                                     |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_autograd                                                    |      1 |       0 |        1 |
| tests/test_numpy_T.py                              | test_numpy_T_rejects_non_tensor                                          |      1 |       0 |        1 |
| tests/test_linalg_cond.py                          | test_linalg_cond                                                         |      1 |       0 |        1 |
| tests/test_linalg_cond.py                          | test_linalg_cond_with_p                                                  |      1 |       0 |        1 |
| tests/test_linalg_cond.py                          | test_linalg_cond_svd                                                     |      1 |       0 |        1 |
| tests/test_affine_grid_generator.py                | test_affine_grid_generator                                               |      1 |       0 |        1 |
| tests/test_geqrf.py                                | test_geqrf                                                               |      1 |       0 |        1 |
| tests/test_geqrf.py                                | test_geqrf_non_contiguous                                                |      1 |       0 |        1 |
| tests/test_geqrf.py                                | test_geqrf_return_structure                                              |      1 |       0 |        1 |
| tests/test_geqrf.py                                | test_geqrf_zero_and_tiny_sizes                                           |      1 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py       | test_accuracy_fractional_max_pool3d_backward                             |      1 |       0 |        1 |
| tests/test_nan_to_num.py                           | test_nan_to_num                                                          |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze_                                                            |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__int_dtypes                                                 |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__non_contiguous                                             |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__expanded_stride_zero                                       |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__storage_offset                                             |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__rejects_out_of_range_dim                                   |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__rejects_out_of_range_dims                                  |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__rejects_duplicate_dims                                     |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__rejects_inplace_on_grad_leaf                               |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__backward                                                   |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__dim                                                        |      1 |       0 |        1 |
| tests/test_squeeze_.py                             | test_squeeze__dims                                                       |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_c_contiguous_stride_normal                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_c_contiguous_stride_with_zero_size                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_f_contiguous_stride_normal                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_f_contiguous_stride_with_zero_size                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_ordered_stride_normal                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_ordered_stride_with_zero_size                                       |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_stride_order                                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_the_same_shape_empty                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_the_same_shape1                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_the_same_shape2                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_the_same_stride_empty                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_the_same_stride1                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_the_same_stride2                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_c_contiguous_empty                                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_all_c_contiguous1                                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_heuristics_for_tile_size                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_heuristics_for_num_warps                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_compute_stride_contiguous                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_compute_stride_transposed_is_not_viewable                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_compute_stride_keeps_transposed_layout                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_compute_stride_unit_dims_any_stride                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_compute_stride_scalar_and_empty                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                          | test_compute_stride_matches_torch_view                                   |      1 |       0 |        1 |
| tests/test_poisson.py                              | test_poisson                                                             |      1 |       0 |        1 |
| tests/test_poisson.py                              | test_poisson_varying_rates                                               |      1 |       0 |        1 |
| tests/test_poisson.py                              | test_poisson_large_lambda                                                |      1 |       0 |        1 |
| tests/test_poisson.py                              | test_poisson_zero_rate                                                   |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward                                                     |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward_autograd_chain                                      |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward_middle_and_negative_dim                             |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward_empty                                               |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward_scalar_input                                        |      1 |       0 |        1 |
| tests/test_cumsum_backward.py                      | test_cumsum_backward_use_gems_entry                                      |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                  | test_bitwise_right_shift                                                 |      1 |       0 |        1 |
| tests/test_bitwise_right_shift.py                  | test_bitwise_right_shift_                                                |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data                                       |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_wide_support                          |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_out                                   |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_special_values                        |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_unsupported_dtype                     |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_invalid_dim                           |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_incompatible_output                   |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test__sparse_softmax_backward_data_dense_inputs_rejected                 |      1 |       0 |        1 |
| tests/test__sparse_softmax_backward_data.py        | test_sparse_softmax_backward_data_dispatch                               |      1 |       0 |        1 |
| tests/test_gru.py                                  | test_gru                                                                 |      1 |       0 |        1 |
| tests/test_gru.py                                  | test_gru_data                                                            |      1 |       0 |        1 |
| tests/test_linalg_slogdet.py                       | test_linalg_slogdet                                                      |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window                                                       |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_periodic                                              |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_beta                                                  |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_degenerate_lengths                                    |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_default_device                                        |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_only_strided_layout                                   |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_negative_length                                       |      1 |       0 |        1 |
| tests/test_kaiser_window.py                        | test_kaiser_window_requires_float_dtype                                  |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add                                                           |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_contiguous_suffix                                         |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_                                                          |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_inplace_contiguous_suffix                                 |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_invalid_index                                             |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_empty_index                                               |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_repeated_indices                                          |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_short_invalid_preserves_input                             |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_multiblock_bounds                                         |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_int32_wide_bound                                          |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_inplace_rejects_expanded_destination                      |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_bf16_repeated_exact_sum                                   |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_bf16_high_precision_reference                             |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_alias_byte_ranges                                         |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_empty_validates_alpha                                     |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_layout_contract                                           |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_empty_contract                                            |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_rejects_invalid_metadata                                  |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_scalar_contract                                           |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_alias_contract                                            |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_lazy_negative_values                                      |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_lazy_negative_index                                       |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_inplace_alias_views                                       |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_revalidates_mutated_index                                 |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_rejects_device_mismatch                                   |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_large_source_address                                      |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_bf16_preserves_fp32_alpha                                 |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_fp16_rejects_finite_alpha_overflow                        |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_fp16_accepts_explicit_nonfinite_alpha_empty               |      1 |       0 |        1 |
| tests/test_index_add.py                            | test_index_add_singleton_noncanonical_stride                             |      1 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                  | test_nll_loss2d_backward                                                 |      1 |       0 |        1 |
| tests/test_foreach_reduction_large.py              | test_large_foreach_reduction_on_device                                   |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander                                                              |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_non_contiguous                                               |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_int                                                          |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_int64_large                                                  |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_negative_values                                              |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_fp64                                                         |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_complex                                                      |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_zero_n                                                       |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_negative_n                                                   |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_invalid_rank                                                 |      1 |       0 |        1 |
| tests/test_vander.py                               | test_vander_output_dtype                                                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleNearest4D.test_nearest_zeros_4d_small                      |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleNearest4D.test_nearest_zeros_4d_medium                     |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleNearest4D.test_nearest_all_padding_modes                   |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleNearest4D.test_nearest_upsample                            |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleNearest4D.test_nearest_downsample                          |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleEdgeCases.test_grid_out_of_bounds_zeros                    |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleEdgeCases.test_grid_out_of_bounds_border                   |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleEdgeCases.test_nan_in_grid                                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleEdgeCases.test_align_corners_difference                    |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleEdgeCases.test_identity_grid                               |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleValidation.test_invalid_input_dimensions                   |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleValidation.test_invalid_mode                               |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleValidation.test_invalid_padding_mode                       |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleValidation.test_bicubic_5d_not_supported                   |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small                    |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBilinear4D.test_bilinear_zeros_4d_small_align_corners      |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBilinear4D.test_bilinear_all_padding_modes                 |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBilinear4D.test_bilinear_upsample                          |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBilinear4D.test_bilinear_downsample                        |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBicubic4D.test_bicubic_zeros_4d_small                      |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleBicubic4D.test_bicubic_all_padding_modes                   |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSample5D.test_5d_nearest_zeros_small                             |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSample5D.test_5d_all_modes_padding                               |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSample5D.test_5d_bicubic_not_supported                           |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_1x1_minimum_size                         |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_2x2_small_size                           |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_4x4_small_size                           |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_256x256_large_size                       |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_512x512_very_large_size                  |      1 |       0 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_1024x1024_very_large_size                |      1 |       0 |        1 |
| tests/test_l1_loss.py                              | test_l1_loss                                                             |      1 |       0 |        1 |
| tests/test_l1_loss.py                              | test_l1_loss_int_reduction                                               |      1 |       0 |        1 |
| tests/test_l1_loss.py                              | test_l1_loss_broadcast                                                   |      1 |       0 |        1 |
| tests/test_l1_loss.py                              | test_l1_loss_empty                                                       |      1 |       0 |        1 |
| tests/test_l1_loss.py                              | test_l1_loss_functional                                                  |      1 |       0 |        1 |
| tests/test_l1_loss.py                              | test_l1_loss_invalid_reduction                                           |      1 |       0 |        1 |
| tests/test_matmul_bias_activation.py               | test_matmul_bias_activation                                              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors                                        |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_weighted                               |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_density                                |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_density_weighted                       |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_non_uniform_bins                       |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_many_bins                              |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_many_bins_multidim                     |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_many_bins_density_weighted             |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_higher_dim_input                       |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_outliers                               |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_boundary_edges                         |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_dims                                   |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_out                                    |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_out_weighted                           |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_bin_edge_precision                     |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_density_zero_total                     |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_density_signed_weights                 |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                  |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_out_resize                             |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_out_dtype_mismatch                     |      1 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py         | test_histogramdd_from_bin_tensors_out_non_contiguous                     |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_operator_markers_are_declared                                       |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_float                                        |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_int                                          |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_bool                                         |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_complex                                      |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_rejects_unsupported_dtype                    |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_list_lengths                                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_mixed_shapes                                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_empty_and_zero_dim                           |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_mixed_dtypes                                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_layouts                                      |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_inplace                                      |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_inplace_writes_through_views                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_inplace_rejects_overlap                      |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_inplace_rejects_promotion                    |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_error_parity                                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_out_overload                                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_foreach_unary_registration_is_live                                  |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_foreach_unary_launch_count_is_independent_of_list_length            |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_foreach_unary_launch_count_scales_with_dtype_groups                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_foreach_unary_launch_count_with_heterogeneous_numel                 |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_unary_complex_large                                |      1 |       0 |        1 |
| tests/test_foreach_unary.py                        | test_accuracy_foreach_abs_complex_large                                  |      1 |       0 |        1 |
| tests/test_randint.py                              | test_randint                                                             |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_value_ranges                              |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_tiny_scale                                |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_f32_scale_edges                           |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_constant                                  |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_inf                                       |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_non_contiguous                            |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_default_reduce_range                      |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_rejects_nan                               |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_rejects_empty                             |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_rejects_complex                           |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_rejects_fp8                               |      1 |       0 |        1 |
| tests/test_choose_qparams_per_tensor.py            | test_choose_qparams_per_tensor_rejects_non_tensor                        |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor                                                 |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_nan_inf                                         |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_sorter                                          |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_noncontiguous                                   |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_scalar                                                 |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_tensor_out                                             |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_scalar_out                                             |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_byte_boundaries                                        |      1 |       0 |        1 |
| tests/test_searchsorted.py                         | test_searchsorted_scalar_byte_boundaries                                 |      1 |       0 |        1 |
| tests/test_native_channel_shuffle.py               | test_native_channel_shuffle                                              |      1 |       0 |        1 |
| tests/test_conv_depthwise3d.py                     | test_conv_depthwise3d                                                    |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py        | test__sparse_semi_structured_apply                                       |      1 |       0 |        1 |
| tests/test__sparse_semi_structured_apply.py        | test_sparse_semi_structured_apply_dispatch                               |      1 |       0 |        1 |
| tests/test_gather.py                               | test_gather                                                              |      1 |       0 |        1 |
| tests/test_gather.py                               | test_gather_strided_index                                                |      1 |       0 |        1 |
| tests/test_gather.py                               | test_gather_backward                                                     |      1 |       0 |        1 |
| tests/test_sspaddmm.py                             | test_sspaddmm                                                            |      1 |       0 |        1 |
| tests/test_sspaddmm.py                             | test_sspaddmm_out                                                        |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                       | test_scaled_softmax_forward                                              |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                       | test_scaled_softmax_backward                                             |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py | test_nested_tensor_from_mask_left_aligned                                |      1 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py | test_nested_tensor_from_mask_left_aligned_edge                           |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh                                                               |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_int_promote                                                   |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_                                                              |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_special_values                                                |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh__integer_rejects                                              |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward                                                      |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_special_values                                       |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_empty                                                |      1 |       0 |        1 |
| tests/test_acosh.py                                | test_acosh_backward_fused_kernel_count                                   |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter                                                  |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_preserves_storage_geometry                       |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_noncontiguous_self                               |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_backward                                         |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_backward_registered_dispatch                     |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_backward_selective_gradients                     |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_backward_noncontiguous_grad                      |      1 |       0 |        1 |
| tests/test_as_strided_scatter.py                   | test_as_strided_scatter_backward_single_kernel                           |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_native_layer_norm                                                   |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm                                                          |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_fp32_affine                                              |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_native_layer_norm_statistics                                        |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_statistics_dtype_matches_aten                            |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_backward                                                 |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_backward_large_m                                         |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_backward_output_mask                                     |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_backward_from_forward                                    |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_native_layer_norm_fp32_statistics                                   |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_nvidia_paths                                             |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_fp32_affine_noncontiguous                                |      1 |       0 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_empty_rows                                               |      1 |       0 |        1 |
| tests/test_ge.py                                   | test_ge                                                                  |      1 |       0 |        1 |
| tests/test_ge.py                                   | test_ge_scalar                                                           |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator                                         |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_identity                                |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_out                                     |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_non_contiguous                          |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_fp64_precision                          |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_out_resizes                             |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_out_non_contiguous                      |      1 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py          | test_cudnn_affine_grid_generator_out_rejects                             |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py       | test_special_chebyshev_polynomial_w                                      |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py       | test_special_chebyshev_polynomial_w_out_of_domain                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py       | test_special_chebyshev_polynomial_w_out                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod                                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_ignores_unstored_zeros                              |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_stored_zero_wins                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_empty_input                                         |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_dtype                                               |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_unsorted_columns                                    |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_empty_rows_and_columns                              |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_out                                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_prod.py                      | test_sparse_csr_prod_rejects_bad_request                                 |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual                                                 |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_alias                                           |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_level                                           |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_non_float_dtypes                                |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_no_active_level                                 |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_shape_mismatch                                  |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_non_contiguous                                  |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_double_dual_rejected                            |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_dispatch_stability                              |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_requires_grad_primal                            |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_reentry_guard_requires_inference_mode           |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_inference_mode                                  |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override          |      1 |       0 |        1 |
| tests/test__make_dual.py                           | test_accuracy__make_dual_registration_wiring                             |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py            | test_backward                                                            |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py            | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py            | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py            | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_nll_loss_forward_backward.py            | test_nll_saved_weight_version_check                                      |      1 |       0 |        1 |
| tests/test_linalg_vecdot.py                        | test_linalg_vecdot                                                       |      1 |       0 |        1 |
| tests/test_linalg_vecdot.py                        | test_linalg_vecdot_out                                                   |      1 |       0 |        1 |
| tests/test_diff.py                                 | test_diff_slow_path_bounds                                               |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_fast_path_tail                                                 |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_strided_input                                                  |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_empty_boundaries                                               |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_zero_order_copy                                                |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_large_second_order                                             |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_graph_replay                                                   |      0 |       1 |        1 |
| tests/test_diff.py                                 | test_diff_launch_boundaries                                              |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | test_grouped_gemm_w8a8                                                   |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | test_grouped_gemm_w8a8_dtypes_tails                                      |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | test_grouped_gemm_w8a8_changing_expert_rows                              |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_native                        |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_int8_extremes                 |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_pipeline                      |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_changing_expert_rows          |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_async                         |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestGroupedInt8GEMM.test_grouped_gemm_w8a8_gemv_cache_tail               |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_extremes                |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_fp8_encodings                |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_int8_cancellation            |      0 |       1 |        1 |
| tests/test_grouped_gemm_w8a8.py                    | TestMetaXGroupedGEMM.test_grouped_gemm_w8a8_sparse_changing_groups       |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_kernel_general_host_tma_vllm_column_major_weight_compile_error   |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_large_shapes                                              |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_transposed_inputs_and_k_tails                             |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_large_shape_entrypoints                                   |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_empty                                              |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_out_resize                                         |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_capped_routes                                      |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_narrow_real_core_dim                               |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_panel_loops                                        |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_broadcast_materialize                              |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_specialized_launch_cap                             |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_review_out_validation                                     |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_dense_nt_out                                                     |      0 |       1 |        1 |
| tests/test_mm.py                                   | test_mm_ascend_nt_over_launch_cap                                        |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                      | test_dense_transpose_detection_matches_torch                             |      0 |       1 |        1 |
| tests/ppu/test_mm_dispatch.py                      | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8                                                         |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_prequantized                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_large_k_scales                                 |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_skinny_epilogue                                |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_dense_reuse                                    |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_graph_updates                                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_empty                                                   |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_output_dtype                                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_independent_and_invalid_out                             |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_broadcast                                      |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_invalid_inputs_and_scales                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_scalar_shapes                                           |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                            |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_default_dtype                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_invalid_epilogue                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_mthreads_strided_epilogue                               |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_hopper_external_scales                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_hopper_torch_interface                                  |      0 |       1 |        1 |
| tests/test_mm_w8a8_fp8.py                          | test_mm_w8a8_fp8_hopper_torch_rowwise                                    |      0 |       1 |        1 |
| tests/test_nan_to_num.py                           | test_nan_to_num_hygon_special_values                                     |      0 |       1 |        1 |
| tests/test_nan_to_num.py                           | test_nan_to_num_hygon_storage_offset                                     |      0 |       1 |        1 |
| tests/test_nan_to_num.py                           | test_nan_to_num_hygon_fallback                                           |      0 |       1 |        1 |
| tests/test_nan_to_num.py                           | test_nan_to_num_hygon_scalar_delegates                                   |      0 |       1 |        1 |
| tests/test_nan_to_num.py                           | test_nan_to_num_hygon_metadata_delegates                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_w8a16_fp8                                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_w8a16_fp8_grouped_scale_nvidia                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_w8a16_fp8_row_scale                                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_edges                                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_all_encodings                                              |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_empty                                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_strides_graph_and_ties                                     |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_validation                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_partition_tails                                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_single_group_scales                                        |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_ascend                                                     |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_edges_ascend                                               |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_maximum_row_ascend                                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_all_finite_encodings_ascend                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_graph_replay_changed_inputs_ascend                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend                    |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_unaligned_storage_and_current_stream_ascend                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_large_k_ascend                                             |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_over_sort_capacity_ascend                                  |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                       | test_topk_fp8_output_dtype_and_strides_ascend                            |      0 |       1 |        1 |
| tests/test_index_add.py                            | test_index_add_graph_replay                                              |      0 |       1 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_2048x2048_extreme_large_size             |      0 |       1 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_4096x4096_extreme_large_size             |      0 |       1 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_5d_64x64x64_large_size                   |      0 |       1 |        1 |
| tests/test_grid_sample.py                          | TestGridSampleExtremeSizes.test_5d_128x128x128_very_large_size           |      0 |       1 |        1 |
| tests/test_acosh.py                                | test_acosh__fp8                                                          |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_backward_mthreads_vendor_dispatch                        |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_contract                                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_strides                                                   |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_special_values                                            |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_real_shape                                                |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_errors                                                    |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_exact_segments                                            |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_core_shapes                                               |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layernorm_large_normalized_extents                                  |      0 |       1 |        1 |
| tests/test_layer_norm.py                           | test_layer_norm_saved_statistics_backward                                |      0 |       1 |        1 |
| TOTAL                                              |                                                                          |    610 |      97 |      707 |
|                             filepath                              |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/test_greater.py                                             | test_greater                                                            |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                             | test_greater_scalar_out                                                 |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_measurement_preserves_native_execution_and_skip_contract           |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_named_binding_handles_default_parameters                           |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_no_baseline_does_not_describe_inputs_or_query_device               |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_real_tensor_descriptors_keep_layout_nested_roles_and_mixed_dtypes  |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_pytest_option_loads_baseline_and_can_reset_to_disabled             |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_scheduler_passes_absolute_baseline_path_as_one_shell_argument      |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_scheduler_imports_shared_report_parser                             |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_factory_benchmark_passes_target_device_to_external_matching        |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_device_objects_are_described_without_allocating_on_an_accelerator  |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_argsort_subclass_accepts_dtype_in_both_runners                     |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_blas_serial_and_worker_run_apply_external_baseline                 |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_blas_subprocess_forwards_baseline_and_preserves_worker_result      |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_blas_external_miss_retains_native_result                           |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_named_metadata_missing_default_parameter_keeps_native_ratio        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                        | test_adaptive_max_pool3d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                                   | test_conv_tbc_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_2d                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_1d                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_lengths                               |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                        | test_nested_view_from_jagged_copy_min_seqlen                            |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_output_mask                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_empty_rows                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_large_n                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_rejects_strided_self                |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_rejects_shape_mismatch              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_rejects_unknown_reduce              |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_rejects_prod                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_sparse_mm_reduce_impl_backward_strided_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_sparse_mm_reduce_impl_backward.py                      | test_dispatch_reaches_gems_impl                                         |      1 |      0 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py                       | test_upsample_trilinear3d_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                          | test_special_i1                                                         |      1 |      0 |       0 |        1 |
| tests/test_special_i1.py                                          | test_special_i1_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__coo_grow                                         |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__coo_identity                                     |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__coo_empty_to_dense_dims                          |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__coo_empty_change_dims                            |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__coo_nonempty_dense_template_raises               |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__coo_shrink_raises                                |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__unsupported_layouts                              |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__storage_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_resize_as_sparse_.py                                   | test_resize_as_sparse__hybrid                                           |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt                                                              |      1 |      0 |       0 |        1 |
| tests/test_rsqrt.py                                               | test_rsqrt_                                                             |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                       | test_pdist_forward                                                      |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                       | test_pdist_forward_p1                                                   |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                       | test_pdist_forward_pinf                                                 |      1 |      0 |       0 |        1 |
| tests/test_pdist_forward.py                                       | test_pdist_forward_general_p                                            |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross                                                              |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_default_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_noncontiguous_input_and_out                                  |      1 |      0 |       0 |        1 |
| tests/test_cross.py                                               | test_cross_rejects_different_input_ranks                                |      1 |      0 |       0 |        1 |
| tests/test_relu6.py                                               | test_relu6                                                              |      1 |      0 |       0 |        1 |
| tests/test_fix.py                                                 | test_fix                                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise2d.py                                    | test_conv_depthwise2d                                                   |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_real                                                         |      1 |      0 |       0 |        1 |
| tests/test_chalf.py                                               | test_chalf_complex                                                      |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py             | test_functional_sym_constrain_range_for_size                            |      1 |      0 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi                                                        |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_layout                                                 |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_boundary_values                                        |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_out_promoted                                           |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_rejects_unsupported_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_rejects_non_tensor_input                               |      1 |      0 |       0 |        1 |
| tests/test_special_psi.py                                         | test_special_psi_out_rejects_incompatible_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                               | test_split_with_sizes_copy                                              |      1 |      0 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                               | test_split_with_sizes_copy_different_dims                               |      1 |      0 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                               | test_split_with_sizes_copy_edge_cases                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_linalg_svd_full_matrices                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_linalg_svd_reduced                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_linalg_svd_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_linalg_svd_orthonormal                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_full_matrices                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_reduced                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_batched                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_compute_uv_false                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_orthonormal                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_driver                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test__linalg_svd_driver_checked_before_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward_matches_native                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward_s_only                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward_none_grads                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward_repeated_values_nan                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                          | test_accuracy_linalg_svd_backward_forward_unchanged                     |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy                                                      |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_value_ranges                                         |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_out_value_ranges                                     |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_rejects_unsupported_dtypes                           |      1 |      0 |       0 |        1 |
| tests/test_neg_view_copy.py                                       | test_neg_view_copy_rejects_non_tensor                                   |      1 |      0 |       0 |        1 |
| tests/test_randperm.py                                            | test_randperm                                                           |      1 |      0 |       0 |        1 |
| tests/test_resolve_neg.py                                         | test_accuracy_resolve_neg                                               |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus                                                           |      1 |      0 |       0 |        1 |
| tests/test_softplus.py                                            | test_softplus_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py              | test_thnn_differentiable_gru_cell_backward                              |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py              | test_thnn_differentiable_gru_cell_backward_noncontiguous                |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py              | test_thnn_differentiable_gru_cell_backward_empty                        |      1 |      0 |       0 |        1 |
| tests/test__thnn_differentiable_gru_cell_backward.py              | test_thnn_differentiable_gru_cell_backward_invalid_shape                |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril                                                               |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_wide_exact_row_dispatch                                       |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_tiny_batched_tile_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_tiny_batched_tile_correctness                                 |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out_resizes                                                   |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out_aliases_input                                             |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out_noncontiguous_out                                         |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out_sliced_leading_batch_out                                  |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out_extreme_diagonal_noncontiguous_out                        |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_out_strided_dispatch_guards                                   |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace                                                       |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_strided_batched_view                                  |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_expanded_view                                         |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_overlapping_as_strided_view                           |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_extreme_diagonal                                      |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_invalid_rank                                                  |      1 |      0 |       0 |        1 |
| tests/test_tril.py                                                | test_tril_inplace_invalid_rank                                          |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py                      | test_batch_norm_impl_index_backward_train                               |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py                      | test_batch_norm_impl_index_backward_eval                                |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py                      | test_batch_norm_impl_index_backward_empty                               |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_                                                             |      1 |      0 |       0 |        1 |
| tests/test_upsample_nearest2d.py                                  | test_upsample_nearest2d                                                 |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                               | test_upsample_bicubic2d_aa                                              |      1 |      0 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py                               | test_upsample_bicubic2d_aa_backward                                     |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_lengths                                             |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_offsets                                             |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_lengths                                    |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_lengths_out                                         |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_offsets_out                                         |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_lengths_out                                |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_offsets_out                                |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_backward_offsets                                    |      1 |      0 |       0 |        1 |
| tests/test_segment_reduce.py                                      | test_segment_reduce_indices_unsupported                                 |      1 |      0 |       0 |        1 |
| tests/test_mv.py                                                  | test_mv                                                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_stable_state_skips_mode_resolution_and_device_changes_recheck      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_expired_auto_failure_invalidates_dispatch_even_after_idle          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_environment_changes_recheck_and_removal_restores_state             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_changed_mode_clears_compiled_entries                               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_failed_resolution_is_not_cached                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_api_include_state_and_registry_changes_invalidate                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_live_mode_switches_preserve_default_cost_and_expanded              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_invalid_live_setting_raises_until_fixed                            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_explicit_default_ignores_irrelevant_model_and_include_changes      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_model_source_is_not_a_mode_selection_dependency                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_auto_fuse_invalidates_all_entries_for_the_same_model               |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_isposinf.py                                            | test_isposinf                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                         | test_index_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_index_copy_.py                                         | test_index_copy_                                                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty          |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                                 | test_elu                                                                |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                                 | test_elu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_elu.py                                                 | test_elu_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_infer_size                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_conversion_and_strides                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_scalar_values                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_invalid_inputs                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_coalesced                                        |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_registration_scope                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_mismatched_devices                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_autograd                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_pin_memory                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_pin_memory_rejection                             |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_large_reduction                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_size_overflow                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_cpu_transfer                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_invariant_check                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_explicit_size                                    |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_explicit_validation                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_explicit_pin_memory                              |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor                                                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out                                            |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_half_way_values                                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_rejects_non_float32                            |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_dtype_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_shape_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_memory_format                                  |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_public_entry_keeps_layout                      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_zero_point_range                               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_contiguous_unchanged                           |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_matches_native_layout                      |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_preserves_offset_and_strides               |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_mismatched_qparams                         |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_rejects_per_channel_out                    |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_aliasing_input                             |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_uses_triton_not_native_copy                |      1 |      0 |       0 |        1 |
| tests/test_quantize_per_tensor.py                                 | test_quantize_per_tensor_out_rejects_internally_overlapping_out         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_fp64_split                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                                 | test_accuracy_adaptive_avg_pool1d_forward                               |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                             | test_isclose                                                            |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                            | test_logspace                                                           |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_                                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_fast                                                   |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_backward_                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_inplace_version                                        |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_lower_tail                                             |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_no_repeated_blocks                                     |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_far_left_tail                                          |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_consecutive_calls_advance_generator                    |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_race_matches_categorical                               |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Long.py                                           | test_cast_Long_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_legit.py                             | test_native_batch_norm_legit                                            |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_legit.py                             | test_native_batch_norm_legit_no_stats                                   |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_legit.py                             | test_native_batch_norm_legit_out                                        |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_csc                                               |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_bsc                                               |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_batched                                           |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_wrong_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out                                               |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_non_contiguous                                |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_resize                                        |      1 |      0 |       0 |        1 |
| tests/test_row_indices_copy.py                                    | test_row_indices_copy_out_dtype_mismatch_raises                         |      1 |      0 |       0 |        1 |
| tests/core/test_external_baseline_runtime.py                      | test_blas_paired_inputs_match_native_abi_before_timing                  |      0 |      1 |       0 |        1 |
| tests/test_argmax.py                                              | test_argmax_all_nan_full_vocab                                          |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_all_nan_mid_vocab                                           |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_partial_nan_is_in_range                                     |      0 |      0 |       1 |        1 |
| tests/test_argmax.py                                              | test_argmax_small_n_all_nan_is_in_range                                 |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_requires_config_and_variant                           |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_rejects_unsafe_variant                                |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_cli_rejects_negative_progress_interval                    |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_status_and_disabled_progress_have_explicit_output_contract         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_rejects_same_platform_with_different_architectures        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_training_exports_platform_identity_and_retained_architecture       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_separates_model_dtype_groups                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_excludes_unsupported_rows                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_routed_training_does_not_export_empty_or_failed_collection         |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_rows_are_flattened_to_streaming_training_jsonl          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_mul_collection_rows_reuse_derived_variant_inputs                   |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_failure_uses_workload_not_model_input_dimensions        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_collection_failure_reports_missing_workload_dimensions             |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_generic_config_timing_serialization_uses_triton_quantile_order     |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_generic_config_progress_interval_handles_environment_values        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_worker_log_forwarding_buffers_partial_lines                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_flagtune_train.py                             | test_worker_environment_contains_device_and_database_overrides          |      0 |      0 |       1 |        1 |
| tests/test_sparse_coo_tensor.py                                   | test_sparse_coo_tensor_device_index                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward                                          |      0 |      0 |       1 |        1 |
| TOTAL                                                             |                                                                         |    238 |      1 |      23 |      262 |
