|                                filepath                                |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_bool_out_benchmark.py                                  | test_bool_out_input_generation_and_case_identity                        |      1 |      0 |       0 |        1 |
| tests/core/test_bool_out_benchmark.py                                  | test_reference_only_uses_bool_out                                       |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d_backward.py                            | test_adaptive_avg_pool3d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_view                                    |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_axis_not_broadcast                      |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_invalid_expand                          |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_dtypes                                  |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_dispatch_stability                      |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_ignores_level                           |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_alias_write_through                     |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs                                                                |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_                                                               |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_forward                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_boundary_layout                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_out                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_out_layout                            |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_out_resizes                           |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add                                                                |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_alpha_one                                                      |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_                                                               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_tensor_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_tensor_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_scalar_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_scalar_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_alpha_one_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_single_input                                          |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_mixed_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_contract_rejects_integer_alpha_before_writes                   |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_contract_uses_result_dtype_for_alpha                           |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_contract_allows_only_cpu_scalars_across_devices                |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_range_before_writes                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_uses_promoted_dtype_for_inplace                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_scalar_abi_before_dispatch                      |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_inplace_cpu_scalar_destination_stays_on_cpu                    |      1 |      0 |       0 |        1 |
| tests/test_addcmul_.py                                                 | test_addcmul_                                                           |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py                                    | test_affine_grid_generator                                              |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale_                          |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__inf                      |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__nan                      |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__mutation_contract        |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__empty_list               |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh                                                            |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_byte_promote                                               |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_int_promote                                                |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_noncontig                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccos_zero_size                                                   |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_many_short_rows                                            |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_many_tiny_rows_extrema                                     |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_accuracy_argsort                                                   |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_byte_boundaries                                            |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_stable_extrema                                             |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_nan_payload_matches_torch                                  |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_scalar_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_invalid_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_strided_3d                                                 |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_ascend_launcher_abi                                        |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_large_tiled_launch_boundary                                |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_merge_buffer_parity                                        |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_shapes                                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_layouts                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_retain_and_accumulate                               |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_saved_input_version                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_no_grad                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_half_rounding_boundary                              |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_double_backward_matches_native                      |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_no_torch_compute                                    |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_                                                    |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward__leaf_error_preserves_input                         |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_inplace_saved_version_is_checked                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_unary_plan_consumes_fresh_gradients_and_saved_hook_layout          |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_recursive_higher_derivatives_match_native                          |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_conjugate_imaginary_loss                                           |      1 |      0 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d                                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d_nan_inf                                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_reduce.py                               | test_accuracy_batch_norm_backward_reduce                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_                                                         |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_various_p                                                |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli                                                          |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_dynamic                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_strides_and_generator                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_inplace_view                                      |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_large_stream                                      |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_negative_views                                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_reject_before_write                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_zero_gradient                                     |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial                                                           |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_large_count                                               |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_varying_prob                                              |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_edge_probs                                                |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_zero_count                                                |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar_tensor.py                                 | test_bitwise_or_scalar_tensor                                           |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_block_diag_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_block_diag_backward_views_higher_order                             |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_block_diag_backward_views_one_input                                |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_general_backward_first_order_only_contract                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_integer_limits                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_cpu                                                     |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                            | test_cdist_forward                                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve                                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_larger_shapes                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_rhs_boundaries                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_upper                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_transpose_contiguous_factor                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_blocked_single_rhs                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_ascend_batched_small_lower_single_rhs               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_ascend_blocked_single_rhs_conditioned               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_fp32_blocked_upper                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_fp32_blocked_lower                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_batch                                               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_broadcast_batch                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_noncontiguous_inputs                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_scaled_inputs                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_conditioned_matrix                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_direct                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_resizes_for_broadcast_result                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_noncontiguous_and_alias                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_rejects_incompatible_dtype                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_rejects_different_device                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_empty_input                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_invalid_inputs                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_empty_rhs_zeroes_factor_grad               |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_function_factor_grad_shares_batch                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_alternating_broadcast                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_dispatcher_autograd                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_forward_only_override_keeps_autograd                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_invalid_grad_shape                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_clamp_tensor                                                       |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_clamp_tensor_                                                      |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_ascend_clamp_tensor_routes_broadcast_before_flat_kernel            |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_ascend_clamp_tensor_inplace_broadcast_keeps_view                   |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack                                                       |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_exception_column_stack                                             |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack_rejects_mismatched_rank                               |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd                                                    |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_zero_value                                         |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_partial_dims                                       |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_scalar_empty_padding_returns_independent_storage                   |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_registered_padding_scalar_payload                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_cpu_reference                            |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_grid_stride                              |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_large_window                             |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_multi_channel                            |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_every_channel_written                    |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_empty_input_zeroes_parameter_grads       |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_empty_input_no_bias                      |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_noncontiguous_grad                       |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_rejects_bad_weight                       |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_autograd_path                            |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_partial_grad_request                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution                                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_batch                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_weight                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_spatial_rank                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_ascend_large_grid                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_ascend_grouped_channel_tiles                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_depthwise                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_transposed                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_is_optional                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_groups                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_input_channel_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_groups_do_not_divide_channels                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_weight                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_shape_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rank_mismatch                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_stride                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_dilation                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_negative_padding                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_output_padding_too_large                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_kernel_larger_than_padded_input                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_dilated_kernel_larger_than_input                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rejects_complex                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_autograd_input_is_detached                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_                                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_self_alias                                   |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_dtype_conversion                             |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_nonempty_shrink_raises                       |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_nonempty_grow                                |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero                                                      |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_empty_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_empty_no_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_negative_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_scalar                                               |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                                            | test_cummin_helper                                                      |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                                            | test_cummin_helper_with_nan                                             |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                                            | test_cummin_helper_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_random                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_random_batch                                                   |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_positive_definite                                              |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_negative_determinant                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_diagonal                                                       |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_singular                                                       |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_errors                                                         |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff                                                               |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_3d                                                            |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_prepend_append                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_slow_path_bounds                                              |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_fast_path_tail                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_strided_input                                                 |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_second_order_rounding                                         |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_empty_boundaries                                              |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_zero_order_copy                                               |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_large_second_order                                            |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_graph_replay                                                  |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_launch_boundaries                                             |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_zero_dim_error                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_int_value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_n_boundaries                                                  |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_dim_all                                                       |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_prepend_append_value_ranges                                   |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_high_dim_shapes                                               |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_sentinels                                                     |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_accuracy                                                      |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_broadcast                                                     |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_non_contiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p                                                    |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p_zero_inputs                                        |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_fractional_p                                                  |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty_raises                                                  |      1 |      0 |       0 |        1 |
| tests/test_dswiglu.py                                                  | test_dswiglu                                                            |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_weighted_empty_mapping                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_zero_dimension                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_chunk_boundaries                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_mean_rounding                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_frequency_error                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_invalid                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_deterministic                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_empty_table                                 |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_enable                                                             |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_enable_with_exclude                                                |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_only_enable                                                        |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_only_enable_with_yaml                                              |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_only_enable_default                                                |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2                                                       |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2                                                               |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2_                                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py       | test_fake_quantize_learnable_per_tensor_affine_backward                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py       | test_fake_quantize_learnable_per_tensor_affine_backward_clamped         |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled  |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__range                                                         |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__integer_identity                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__infinite_values                                               |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__empty_and_zero_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_strided_storage                                         |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_version                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_inplace_autograd                                        |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_forward_ad                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_rejects_before_write                                    |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_inference_rejects_before_write                          |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_fp8_encodings                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_dynamic_broadcast_tail                                             |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_dynamic_mixed_stride                                               |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_special_values_and_wide_exponents                                  |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_bounded_exponent_guard                                             |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_small_bounded_tiles                                    |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_normal_and_exceptional_tiles                           |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_complex_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_broadcast_grad                                         |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_negative_view_grad                                     |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_gradient_across_double_overflow                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_reduction_large.py                                  | test_large_foreach_reduction_on_device                                  |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                           | test_frobenius_norm                                                     |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                           | test_frobenius_norm_zero_size                                           |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                           | test_frobenius_norm_duplicate_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                                       | test_fused_add_rms_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_gather_block_quantized.py                                   | test_gather_block_quantized                                             |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater                                                            |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                                  | test_greater_scalar_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_accuracy                                            |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_large_weight_offset                                 |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_core_api                                            |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_invalid_core_limit                                  |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_core_api_unavailable                                |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_group_boundaries                                    |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_rejects_invalid_group_list_type                     |      1 |      0 |       0 |        1 |
| tests/test_grouped_matmul.py                                           | test_grouped_matmul_rejects_invalid_metadata                            |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward_grad_input                                     |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type                          |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_dense_family             |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_sparse_family            |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_opaque                   |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py                         | test_accuracy_has_compatible_shallow_copy_type_cross_family             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                              | test_histogramdd_basic                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                              | test_histogramdd_with_range                                             |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                              | test_histogramdd_density                                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                              | test_histogramdd_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                              | test_histogramdd_degenerate_range                                       |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                                    | test_hypot                                                              |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                                    | test_hypot_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                                 | test_special_gammaincc                                                  |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                                 | test_igammac_                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_acc_false                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_acc_true                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__acc_false                                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__acc_true                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_error_all_none                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__error_all_none                                          |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_mixed_none_and_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__logical_grid_is_capped_and_stride_covers_all_tiles      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_mthreads_index_put__generated_kernel_widens_offsets_and_caps_grid  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__single_element_index                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_backward_single_grad_operand                             |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_row_backward_contract                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_boolean_coordinate_views                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_checked_broadcast                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_short_joint_scalar_accumulate                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_scalar_mask_inplace_preserves_storage                       |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_duplicate_accumulate                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_accepts_expanded_input_without_mutation                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_expanded_short_rows                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_expanded_short_row_autograd                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_overlap_guard_precedes_prepare                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_expanded_leading_bool_rows                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_boolean_normalized_once_public                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_disjoint_values_shared_storage_public                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__empty_selection_noop                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__negative_index_wraps                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put__half_accumulate_duplicates                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_mask_overwrite_partial_tile                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_half_accumulate_row_broadcast                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_complete_row_tail                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_narrow_owner_accumulate                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_narrow_owner_vjp                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_scalar_slices                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_scalar_slice_vjp                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_mask_accumulate                                   |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_mask_accumulate_vjp                               |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_mixed_nonleading_slice                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_mixed_nonleading_slice_vjp                        |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_paired_overwrite                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_shared_coordinates                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_paired_overwrite_vjp                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_point_accumulate                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_point_accumulate_vjp                              |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_mixed_index_gradients                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_negative_view                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_zero_extent_prefix_mask                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_two_row_updates_preserve_precision_and_layout            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_scalar_mask_overlap                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_nonleading_mask_gradient                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_index_put_broadcast_accumulation_workspace                         |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_row_grid_limit                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                                | test_ascend_index_put_repeated_mixed_updates                            |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                                            | test_instance_norm                                                      |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                                            | test_instance_norm_running_var_recovery                                 |      1 |      0 |       0 |        1 |
| tests/test_instance_norm.py                                            | test_instance_norm_running_var_non_negative                             |      1 |      0 |       0 |        1 |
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
| tests/test_nan_to_num_.py                                              | test_nan_to_num_                                                        |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_dispatch_and_compute                                               |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_native_dropout_backward.py                                  | test_constant_mask_scale_boundaries                                     |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                                | test_negative_                                                          |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                                | test_negative__low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                         | test_nested_tensor_softmax_with_shape                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py                         | test_nested_tensor_softmax_with_shape_full_length                       |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d.py                                               | test_nll_loss2d                                                         |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d.py                                               | test_nll_loss2d_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_numpy.py                                            | test_nonzero_numpy                                                      |      1 |      0 |       0 |        1 |
| tests/test_nonzero_numpy.py                                            | test_nonzero_numpy_low_precision                                        |      1 |      0 |       0 |        1 |
| tests/test_normal_functional.py                                        | test_normal_functional                                                  |      1 |      0 |       0 |        1 |
| tests/test_ones.py                                                     | test_ones                                                               |      1 |      0 |       0 |        1 |
| tests/test_ones.py                                                     | test_ones_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_pad_circular.py                                             | test_pad_circular                                                       |      1 |      0 |       0 |        1 |
| tests/test_permute_copy.py                                             | test_permute_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson                                                            |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson_varying_rates                                              |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson_large_lambda                                               |      1 |      0 |       0 |        1 |
| tests/test_poisson.py                                                  | test_poisson_zero_rate                                                  |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_dispatch_and_compute                                               |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_saved_hooks_and_fresh_data                                         |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_scalar_forward_preserves_upstream_nan_semantics                    |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_scalar_backward_native_cuda_rounding                               |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_inference_bypasses_autograd_function                               |      1 |      0 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_backward_zero_and_negative_base                                    |      1 |      0 |       0 |        1 |
| tests/test_randn_like.py                                               | test_randn_like                                                         |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                                         | test_reflection_pad1d                                                   |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad1d.py                                         | test_reflection_pad1d_out                                               |      1 |      0 |       0 |        1 |
| tests/test_relu6.py                                                    | test_relu6                                                              |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d.py                                        | test_replication_pad3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_resolve_neg.py                                              | test_accuracy_resolve_neg                                               |      1 |      0 |       0 |        1 |
| tests/test_resolve_neg.py                                              | test_resolve_neg_integer                                                |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_single_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_multi_dims                                                    |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_flatten                                                       |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_with_non_dense_input                                          |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_int16_edges                                                   |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_ascend_channels_last                                          |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_ascend_conjugate_channels_last                                |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_ascend_preserves_float_bits                                   |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_ascend_registered_forward_backward                            |      1 |      0 |       0 |        1 |
| tests/test_roll.py                                                     | test_roll_ascend_tile_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_with_noise_backward.py                                | test_rrelu_with_noise_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_safe_softmax.py                                             | test_safe_softmax                                                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                        | test_scaled_grouped_mm                                                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                        | test_scaled_grouped_mm_fp8_core                                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                        | test_scaled_grouped_mm_fp8_encodings                                    |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                        | test_scaled_grouped_mm_scale_before_output_cast                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                                        | test_scaled_grouped_mm_reduction_addressing                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scatter_reduce                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_registered_forward_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_large_product_cpu64                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_index_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_prepared_fresh_gradients                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_prepared_saved_tensor_hook_layout                                  |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scalar_scatter_vjp                                                 |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scalar_scatter_native_unsupported_gradient_shape                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scalar_scatter_invalid_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scatter_reduce_large_source_statistics                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scatter_reduce_linear_stats_multidimensional_offsets               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_frozen_larger_source                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_scatter_reduce_padded_columns                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_backward_invalid_column                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_registered_scatter_reduce_gradient                                 |      1 |      0 |       0 |        1 |
| tests/test_selu.py                                                     | test_selu                                                               |      1 |      0 |       0 |        1 |
| tests/test_selu.py                                                     | test_selu_                                                              |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_vjp                                                                |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_backward_mixed_dtype_contract                                      |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_backward_integral_promotion                                        |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_registered_forward_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_registered_backward_schema                                         |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_out_partial_overlap                                                |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_pointwise_autograd                                                 |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_native_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_silu_backward.py                                            | test_second_derivatives_input_and_incoming_gradient                     |      1 |      0 |       0 |        1 |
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
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py                 | test_nnpack_spatial_convolution_backward_bias_only                      |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_nnpack_spatial_convolution_xpu.py                 | test_nnpack_spatial_convolution_weight_grad_cancellation                |      0 |      0 |       1 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_complex                                                        |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_create_graph                                          |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_layout_and_broadcast_precision                        |      0 |      0 |       1 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_range_fp8                                                  |      0 |      0 |       1 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_float64                                             |      0 |      0 |       1 |        1 |
| tests/test_asinh_backward.py                                           | test_unary_plan_uses_current_stream_after_warmup                        |      0 |      0 |       1 |        1 |
| tests/test_asinh_backward.py                                           | test_native_cuda_low_precision_rounding_regression                      |      0 |      0 |       1 |        1 |
| tests/test_block_diag_backward.py                                      | test_backward_uses_gems_compute                                         |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_negative_view                                           |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_sparse                                                  |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_small_gather_single_rhs                             |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_fp64_blocked                                        |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex                                             |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_noncontiguous                               |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_broadcast                                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_small_gather_conditioned                    |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_blocked                                     |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_blocked_conditioned                         |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_lazy_conjugate_upper                        |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_lazy_conjugate_with_all_gems                |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_safe_dtype_cast                                 |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_function_autograd                                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_backward_rejected                           |      0 |      0 |       1 |        1 |
| tests/test_clamp_tensor.py                                             | test_musa_singleton_reversed_bounds_matches_cpu                         |      0 |      0 |       1 |        1 |
| tests/test_clamp_tensor.py                                             | test_musa_inplace_reversed_scalar_bounds_matches_cpu                    |      0 |      0 |       1 |        1 |
| tests/test_constant_pad_nd.py                                          | test_padding_fp64_fill_keeps_scalar_bits                                |      0 |      0 |       1 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_fp64                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_forward.py                                  | test_cudnn_attention_forward                                            |      0 |      0 |       1 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64                                                          |      0 |      0 |       1 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64_fractional_p                                             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_hygon_alignment                             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_native                                      |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_empty_table_invalid           |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_max                                |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_masked_indices                     |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2_large_fp32                                            |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2_sdnn_boundary                                         |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward                                                |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                                      | test_hardshrink_backward_special_values                                 |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                                | test_index_put__large_n_grid                                            |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                                | test_index_put__large_strided_offset                                    |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                                | test_index_put__bf16_strided_boundary                                   |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                                | test_kunlun_index_put_ordered_duplicate_strided_slices                  |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                                | test_kunlun_index_put_empty_slice_no_fast_launch                        |      0 |      0 |       1 |        1 |
| tests/test_index_put.py                                                | test_kunlun_integer_bounds_preserve_legal_edges                         |      0 |      0 |       1 |        1 |
| tests/test_layer_norm_backward.py                                      | test_gcu300_backward_operand_layout                                     |      0 |      0 |       1 |        1 |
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
| tests/test_nan_to_num_.py                                              | test_nan_to_num__dense_values                                           |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__subnormal_bit_exact                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__noncontiguous_integer                                  |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num_.py                                              | test_nan_to_num__noncontiguous_complex                                  |      0 |      0 |       1 |        1 |
| tests/test_native_dropout_backward.py                                  | test_nondefault_stream                                                  |      0 |      0 |       1 |        1 |
| tests/test_negative_.py                                                | test_negative__fp8                                                      |      0 |      0 |       1 |        1 |
| tests/test_pow_backward.py                                             | test_nondefault_stream                                                  |      0 |      0 |       1 |        1 |
| tests/test_pow_backward.py                                             | test_large_double_gradient                                              |      0 |      0 |       1 |        1 |
| tests/test_relu6.py                                                    | test_relu6_inplace_non_contiguous                                       |      0 |      0 |       1 |        1 |
| tests/test_relu6.py                                                    | test_relu6_nan_propagation                                              |      0 |      0 |       1 |        1 |
| tests/test_roll.py                                                     | test_roll_backward_single_kernel                                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_backward.py                                  | test_prepared_current_stream_and_hooks                                  |      0 |      0 |       1 |        1 |
| tests/test_silu_backward.py                                            | test_backward_input_device_guard                                        |      0 |      0 |       1 |        1 |
| tests/test_silu_backward.py                                            | test_double_precision_gradcheck_and_gradgradcheck                       |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_range_boundary                                  |      0 |      1 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_integer_padding_scalar_is_exact                                    |      0 |      1 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_pad_entry_keeps_wide_integer_fill                                  |      0 |      1 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_wide_integer_padding_strided_legal_crop                            |      0 |      1 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_pow_tensor_single_required_gradient_and_broadcast                  |      0 |      1 |       0 |        1 |
| tests/test_pow_backward.py                                             | test_pow_repeated_vjp_with_changing_grad_layout                         |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                         |    604 |      6 |     141 |      751 |
|                   filepath                    |                         function                         | passed | skipped | SUBTOTAL |
| --------------------------------------------- | -------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_slice_scatter_backward.py          | test_vjp                                                 |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_registered_forward_backward                         |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_index_autograd                                      |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_prepared_fresh_gradients                            |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_prepared_saved_tensor_hook_layout                   |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_slice_supplied_gradient                             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_fused_forward_layout_and_slice_defaults             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_empty_forward                                       |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_metadata_only_backward_saves_no_tensors             |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_output_inplace_mutation_then_backward               |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d_backward.py  | test_slow_conv_transpose3d_backward                      |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm                                        |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_broadcast                              |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_out                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_noncontiguous                          |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_rejects_shape_mismatch                 |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_dense_mat1_fallback                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_dense_mat1_uses_gems_addmm             |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_out_resize                             |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_dispatch_reaches_gems_impl                          |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_sparse_addmm_out_dense_mat1                         |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                    | test_out_overload_dispatch_reaches_gems_impl             |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py               | test_sparse_csc_tensor_explicit_size                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py               | test_sparse_csc_tensor_infer_size                        |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py               | test_sparse_csc_tensor_infer_size_trailing_empty_rows    |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py               | test_sparse_csc_tensor_aliases_values                    |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py               | test_sparse_csc_tensor_rejects_dtype_mismatch            |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py               | test_sparse_csc_tensor_roundtrip_to_csr                  |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py               | test_backend_overrides_existing_export                   |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py               | test_backend_adds_declared_name                          |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py               | test_backend_internal_function_is_not_exported           |      1 |       0 |        1 |
| tests/test_spec_op_registrar.py               | test_declared_exports_ignores_wildcard                   |      1 |       0 |        1 |
| tests/test_special_digamma.py                 | test_special_digamma_large                               |      1 |       0 |        1 |
| tests/test_special_digamma.py                 | test_special_digamma_small_positive                      |      1 |       0 |        1 |
| tests/test_special_digamma.py                 | test_special_digamma_negative                            |      1 |       0 |        1 |
| tests/test_special_digamma.py                 | test_special_digamma_mid                                 |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py   | test_special_hermite_polynomial_he                       |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py   | test_special_hermite_polynomial_he_scalar_x              |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py   | test_special_hermite_polynomial_he_scalar_scalar         |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py   | test_special_legendre_polynomial_p                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py   | test_special_legendre_polynomial_p_various_n             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_small_int                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out                      |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out_rejects_integral_out |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_zero_pole                |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_value_ranges             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_int_grid                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_positive_grids           |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_scalar_params            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out_grid                 |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_out_zero_pole            |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_noncontiguous            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_small_int                           |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_x_zero                              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_y_nan                               |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_value_ranges                        |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_int_grid                            |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_y_boundary                          |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_inf_combos                          |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_params                              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_broadcast                           |      1 |       0 |        1 |
| tests/test_square.py                          | test_square                                              |      1 |       0 |        1 |
| tests/test_square.py                          | test_square_                                             |      1 |       0 |        1 |
| tests/test_square.py                          | test_square_out                                          |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward                                        |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_dim                                    |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_dispatch                               |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_complex                                |      1 |       0 |        1 |
| tests/test_std_backward.py                    | test_std_backward_cpu_scope                              |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes_                                           |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__negative_dims                             |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__non_contiguous                            |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__scalar_and_empty                          |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__aliasing                                  |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter                           |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__version_counter_identity                  |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__invalid_dims                              |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__expanded_overlap                          |      1 |       0 |        1 |
| tests/test_swapaxes_.py                       | test_swapaxes__int_dtypes                                |      1 |       0 |        1 |
| tests/test_tan.py                             | test_tan                                                 |      1 |       0 |        1 |
| tests/test_tan.py                             | test_tan_                                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py            | test_thnn_fused_lstm_cell                                |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell.py            | test_thnn_fused_lstm_cell_with_bias                      |      1 |       0 |        1 |
| tests/test_topk_backward.py                   | test_topk_backward                                       |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss                                 |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_p1_eps                          |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_extremal_p                      |      1 |       0 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_empty_feature_dim               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw               |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_with_offset   |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_edge_cases    |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py    | test_accuracy_underscore_sobol_engine_draw_large         |      1 |       0 |        1 |
| tests/test_unique_consecutive.py              | test_accuracy_unique_consecutive                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_vjp                                                 |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_registered_forward_backward                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_masked_broadcast                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_index_autograd                                      |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_negative_indices_forward_parity                     |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_backward.py    | test_masked_index_does_not_save_input_values             |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py | test_upsample_bilinear2d_aa_backward                     |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact1d.py        | test_accuracy__upsample_nearest_exact1d                  |      1 |       0 |        1 |
| tests/test_view_copy.py                       | test_view_copy                                           |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_end_to_end                            |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_direct                                |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_expanded_grad                         |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_empty                                 |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_noncontiguous                         |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_forward_only_override                 |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_rejected_call_preserves_data          |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_version_increments_exactly_once       |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_grid_capped_at_program_limit          |      1 |       0 |        1 |
| tests/test_zero_backward.py                   | test_zero_backward_keeps_cpu_autograd                    |      1 |       0 |        1 |
| tests/test_slice_scatter_backward.py          | test_prepared_current_stream_and_hooks                   |      0 |       1 |        1 |
| tests/test_slice_scatter_backward.py          | test_same_device_backend_requirement                     |      0 |       1 |        1 |
| tests/test_special_modified_bessel_k1.py      | test_special_modified_bessel_k1_float8                   |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_float8                              |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                 | test_special_xlog1py_fp8_grid                            |      0 |       1 |        1 |
| tests/test_triplet_margin_loss.py             | test_triplet_margin_loss_broadcast_and_promotion         |      0 |       1 |        1 |
| tests/test_vander_kunlunxin.py                | test_vander_large_flat_offset                            |      0 |       1 |        1 |
| TOTAL                                         |                                                          |    114 |       7 |      121 |
