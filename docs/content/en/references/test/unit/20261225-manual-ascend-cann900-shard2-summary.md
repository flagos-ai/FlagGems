|                                filepath                                |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_benchmark_recording.py                                 | test_supported_timings_survive_partial_skips                              |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_later_parameter_cannot_hide_failure                                  |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_teardown_failure_overrides_successful_call                           |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_all_skipped_parameters_remain_skipped                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_reference_only_reporting_is_unchanged                                |      1 |      0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                                 | test_recording_disabled_leaves_results_untouched                          |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_preserves_values_and_metadata                             |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_observes_view_values_without_mutation                     |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_changed_values                                    |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_wrong_shape                                       |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_wrong_dtype                                       |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_rejects_wrong_device                                      |      1 |      0 |       0 |        1 |
| tests/core/test_value_comparison.py                                    | test_comparison_allows_host_only_contracts                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py              | test_official_triton_replay_uses_fixed_retry_count                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py              | test_official_triton_vendor_backend_uses_graph_replay                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py              | test_official_triton_unsupported_replay_falls_back_to_event               |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d                                                  |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public                                           |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_out                                              |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_4d_input                                         |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_dispatch_kernels                                 |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_out_4d_input                                     |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_out_overload                              |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_out_overload_4d_input                     |      1 |      0 |       0 |        1 |
| tests/test__adaptive_avg_pool3d.py                                     | test_adaptive_avg_pool3d_public_backward                                  |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_view                                      |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_axis_not_broadcast                        |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_invalid_expand                            |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_dtypes                                    |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_dispatch_stability                        |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_ignores_level                             |      1 |      0 |       0 |        1 |
| tests/test__remove_batch_dim.py                                        | test_accuracy__remove_batch_dim_alias_write_through                       |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs                                                                  |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_registered_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_forward                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_boundary_layout                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_out                                     |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_out_layout                              |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool2d.py                                      | test_accuracy_adaptive_avg_pool2d_out_resizes                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add                                                                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_alpha_one                                                        |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_tensor_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_tensor_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_scalar_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_scalar_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_alpha_one_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_registered_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_single_input                                            |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_mixed_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_backward_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_contract_rejects_integer_alpha_before_writes                     |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_contract_uses_result_dtype_for_alpha                             |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_contract_allows_only_cpu_scalars_across_devices                  |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_range_before_writes                               |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_range_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_uses_promoted_dtype_for_inplace                   |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_integral_alpha_scalar_abi_before_dispatch                        |      1 |      0 |       0 |        1 |
| tests/test_add.py                                                      | test_add_inplace_cpu_scalar_destination_stays_on_cpu                      |      1 |      0 |       0 |        1 |
| tests/test_addcmul_.py                                                 | test_addcmul_                                                             |      1 |      0 |       0 |        1 |
| tests/test_affine_grid_generator.py                                    | test_affine_grid_generator                                                |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale_                            |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__inf                        |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__nan                        |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__mutation_contract          |      1 |      0 |       0 |        1 |
| tests/test_amp_foreach_non_finite_check_and_unscale_.py                | test_amp_foreach_non_finite_check_and_unscale__empty_list                 |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh                                                              |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_byte_promote                                                 |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_int_promote                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_noncontig                                                    |      1 |      0 |       0 |        1 |
| tests/test_arccosh.py                                                  | test_arccos_zero_size                                                     |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_many_short_rows                                              |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_many_tiny_rows_extrema                                       |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_accuracy_argsort                                                     |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_byte_boundaries                                              |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_stable_extrema                                               |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_nan_payload_matches_torch                                    |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_scalar_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_invalid_dim                                                  |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_strided_3d                                                   |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_ascend_launcher_abi                                          |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_large_tiled_launch_boundary                                  |      1 |      0 |       0 |        1 |
| tests/test_argsort.py                                                  | test_argsort_merge_buffer_parity                                          |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_shapes                                                |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_layouts                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_retain_and_accumulate                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_saved_input_version                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_no_grad                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_half_rounding_boundary                                |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_double_backward_matches_native                        |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_no_torch_compute                                      |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_                                                      |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward__leaf_error_preserves_input                           |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_inplace_saved_version_is_checked                                     |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_unary_plan_consumes_fresh_gradients_and_saved_hook_layout            |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_recursive_higher_derivatives_match_native                            |      1 |      0 |       0 |        1 |
| tests/test_asinh_backward.py                                           | test_conjugate_imaginary_loss                                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d                                                           |      1 |      0 |       0 |        1 |
| tests/test_atleast_3d.py                                               | test_atleast_3d_nan_inf                                                   |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_reduce.py                               | test_accuracy_batch_norm_backward_reduce                                  |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_                                                           |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_various_p                                                  |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli                                                            |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_dynamic                                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_strides_and_generator                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_inplace_view                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_large_stream                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_negative_views                                      |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_reject_before_write                                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                                | test_bernoulli_ascend_zero_gradient                                       |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial                                                             |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_large_count                                                 |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_varying_prob                                                |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_edge_probs                                                  |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_zero_count                                                  |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                                 | test_binomial_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar_tensor.py                                 | test_bitwise_or_scalar_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_block_diag_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_block_diag_backward_views_higher_order                               |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_block_diag_backward_views_one_input                                  |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                                      | test_general_backward_first_order_only_contract                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_strided                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_special_values                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_integer_limits                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_cpu                                                       |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                            | test_cdist_forward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve                                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_larger_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_rhs_boundaries                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_upper                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_transpose_contiguous_factor                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_blocked_single_rhs                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_ascend_batched_small_lower_single_rhs                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_ascend_blocked_single_rhs_conditioned                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_fp32_blocked_upper                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_fp32_blocked_lower                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_batch                                                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_broadcast_batch                                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_noncontiguous_inputs                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_scaled_inputs                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_conditioned_matrix                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_accuracy                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_direct                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_resizes_for_broadcast_result                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_noncontiguous_and_alias                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_rejects_incompatible_dtype                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_rejects_different_device                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_empty_input                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_invalid_inputs                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_empty_rhs_zeroes_factor_grad                 |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_function_factor_grad_shares_batch                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_alternating_broadcast                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_dispatcher_autograd                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_forward_only_override_keeps_autograd                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_invalid_grad_shape                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_clamp_tensor                                                         |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_clamp_tensor_                                                        |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_ascend_clamp_tensor_routes_broadcast_before_flat_kernel              |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                             | test_ascend_clamp_tensor_inplace_broadcast_keeps_view                     |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack                                                         |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_exception_column_stack                                               |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                             | test_column_stack_rejects_mismatched_rank                                 |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd                                                      |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_zero_value                                           |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_constant_pad_nd_partial_dims                                         |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_integer_padding_scalar_is_exact                                      |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_scalar_empty_padding_returns_independent_storage                     |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_pad_entry_keeps_wide_integer_fill                                    |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_wide_integer_padding_strided_legal_crop                              |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd.py                                          | test_registered_padding_scalar_payload                                    |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_cpu_reference                              |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_grid_stride                                |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_large_window                               |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_multi_channel                              |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_every_channel_written                      |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_empty_input_zeroes_parameter_grads         |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_empty_input_no_bias                        |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_noncontiguous_grad                         |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_rejects_bad_weight                         |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_autograd_path                              |      1 |      0 |       0 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_partial_grad_request                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_batch                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_noncontiguous_weight                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_spatial_rank                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_ascend_large_grid                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_ascend_grouped_channel_tiles                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_depthwise                                                |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_transposed                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_is_optional                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_groups                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_input_channel_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_groups_do_not_divide_channels                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_empty_weight                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_bias_shape_mismatch                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rank_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_stride                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_non_positive_dilation                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_negative_padding                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_output_padding_too_large                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_kernel_larger_than_padded_input                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_dilated_kernel_larger_than_input                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_rejects_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                              | test_convolution_autograd_input_is_detached                               |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_                                               |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_self_alias                                     |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_dtype_conversion                               |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_nonempty_shrink_raises                         |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                                   | test_copy_sparse_to_sparse_nonempty_grow                                  |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero                                                        |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_empty_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_empty_no_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_negative_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                                            | test_count_nonzero_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                                            | test_cummin_helper                                                        |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                                            | test_cummin_helper_with_nan                                               |      1 |      0 |       0 |        1 |
| tests/test_cummin_helper.py                                            | test_cummin_helper_dim                                                    |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_random                                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_random_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_positive_definite                                                |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_negative_determinant                                             |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_diagonal                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_singular                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_empty                                                            |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                      | test_det_errors                                                           |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff                                                                 |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_3d                                                              |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_prepend_append                                                  |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_slow_path_bounds                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_fast_path_tail                                                  |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_strided_input                                                   |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_second_order_rounding                                           |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_empty_boundaries                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_zero_order_copy                                                 |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_large_second_order                                              |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_graph_replay                                                    |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_launch_boundaries                                               |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_byte                                                            |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_zero_dim_error                                                  |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_value_ranges                                                    |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_int_value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_n_boundaries                                                    |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_dim_all                                                         |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_prepend_append_value_ranges                                     |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_high_dim_shapes                                                 |      1 |      0 |       0 |        1 |
| tests/test_diff.py                                                     | test_diff_sentinels                                                       |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_accuracy                                                        |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_broadcast                                                       |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p                                                      |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_negative_p_zero_inputs                                          |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_fractional_p                                                    |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_dist.py                                                     | test_dist_empty_raises                                                    |      1 |      0 |       0 |        1 |
| tests/test_dswiglu.py                                                  | test_dswiglu                                                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_weighted_empty_mapping                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_zero_dimension                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_chunk_boundaries                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_mean_rounding                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_sparse_frequency_error                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_invalid                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_deterministic                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_empty_table                                   |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_enable                                                               |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_enable_with_exclude                                                  |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_only_enable                                                          |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_only_enable_with_yaml                                                |      1 |      0 |       0 |        1 |
| tests/test_enable_api.py                                               | test_only_enable_default                                                  |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2                                                         |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2                                                                 |      1 |      0 |       0 |        1 |
| tests/test_exp2.py                                                     | test_exp2_                                                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py       | test_fake_quantize_learnable_per_tensor_affine_backward                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_tensor_affine_backward.py       | test_fake_quantize_learnable_per_tensor_affine_backward_clamped           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_rounding                                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_tensor_qparams_extreme_values                          |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams.py | test_fake_quantize_per_tensor_affine_cachemask_tensor_qparams_disabled    |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__byte                                                            |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__range                                                           |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__integer_identity                                                |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__infinite_values                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix__empty_and_zero_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_strided_storage                                           |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_version                                                   |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_inplace_autograd                                          |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_forward_ad                                                |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_rejects_before_write                                      |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_inference_rejects_before_write                            |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                     | test_fix_ascend_fp8_encodings                                             |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_dynamic_broadcast_tail                                               |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_dynamic_mixed_stride                                                 |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_special_values_and_wide_exponents                                    |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_bounded_exponent_guard                                               |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_small_bounded_tiles                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_normal_and_exceptional_tiles                             |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_complex_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_broadcast_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_negative_view_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_float_power_tensor_tensor.py                                | test_float_power_gradient_across_double_overflow                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_sign_special_values.py                              | test_sign_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_full.py                                                     | test_full                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py              | test_q_path                                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py              | test_kv_path                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py              | test_combined                                                             |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_float                                         |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_duplicate                                     |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_int                                           |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_edge                                          |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_negative_dim                                  |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar                                        |      1 |      0 |       0 |        1 |
| tests/test_gather_sparse_backward.py                                   | test_gather_sparse_backward_scalar_paths                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal                                                        |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar                                                 |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_byte                                            |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_                                                       |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte                                                  |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__byte_scalar                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar_                                                |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__byte                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_range                                           |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_range                                             |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__float_scalar_params                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_params                                     |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__same_value_extremes                                   |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__float_range                                    |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal_scalar__int_range                                      |      1 |      0 |       0 |        1 |
| tests/test_greater_equal.py                                            | test_greater_equal__int_scalar_float_wrap                                 |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                      | test_gru                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                      | test_gru_data                                                             |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid_                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid__non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid__special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                              | test_hardsigmoid_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_same_tensors                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_tensors_same_shape                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_view_of_same_storage                         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_as_strided_views                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_dtypes                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_different_shapes_different_storages          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_empty_tensors                                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_chunk_views                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dtype_sweep                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                                   | test__has_same_storage_numel_dispatch_stability                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors                                         |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weighted                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density                                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_weighted                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_non_uniform_bins                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_multidim                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_many_bins_density_weighted              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_higher_dim_input                        |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_outliers                                |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_boundary_edges                          |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_dims                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out                                     |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_weighted                            |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_weight_dtype_mismatch                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_resize                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_dtype_mismatch                      |      1 |      0 |       0 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_out_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                                   | test_hypot_                                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                                         | test_igammac_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__acc_false                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__acc_true                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__unsafe_param                                        |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__error_all_none                                      |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__mixed_none_indices                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__empty_selection_noop                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__negative_index_wraps                                |      1 |      0 |       0 |        1 |
| tests/test_index_put_impl_.py                                          | test__index_put_impl__half_accumulate_duplicates                          |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_gems_route                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_out_gems_route                                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm                                                               |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_int32_overflow                                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_out_int32_overflow                                            |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_observes_mat2_inplace_updates                                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_observes_inference_mat2_inplace_updates                       |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_does_not_reuse_packed_mat2_for_distinct_alias                 |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_out_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_out_k_zero                                                    |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_invalid_inputs                                                |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_mixed_input_devices                                           |      1 |      0 |       0 |        1 |
| tests/test_int_mm.py                                                   | test_int_mm_out_validation                                                |      1 |      0 |       0 |        1 |
| tests/test_isclose.py                                                  | test_isclose                                                              |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                                     | test_ixor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                                     | test_ixor_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                                      | test_le_                                                                  |      1 |      0 |       0 |        1 |
| tests/test_le_.py                                                      | test_le_scalar_                                                           |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma__value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_well_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma__well_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_large_positive                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma__large_positive                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_negative_poles                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_missing_lgamma_uses_fallback                                         |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_fallback_lgamma                                                      |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma                                                               |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_                                                              |      1 |      0 |       0 |        1 |
| tests/test_lgamma_.py                                                  | test_lgamma_byte_                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_noncontiguous_input_and_out                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_rejects_different_input_ranks                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                                        | test_linalg_ldl_factor                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                          | test_linalg_lu_solve                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                          | test_linalg_lu_solve_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                         | test_accuracy_linalg_multi_dot                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                         | test_accuracy_linalg_multi_dot_out                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                         | test_accuracy_linalg_multi_dot_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                         | test_error_linalg_multi_dot_requires_two_tensors                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander_with_N                                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p                                                                |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_                                                               |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p__value_ranges                                                  |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_expanded_grad                                         |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_matches_aten_rounding                                 |      1 |      0 |       0 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_via_torch_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                                      | test_log_sigmoid_forward                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid_forward.py                                      | test_log_sigmoid_forward_known_values                                     |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                               | test_logical_or                                                           |      1 |      0 |       0 |        1 |
| tests/test_logical_or.py                                               | test_logical_or_                                                          |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                                       | test_lt                                                                   |      1 |      0 |       0 |        1 |
| tests/test_lt.py                                                       | test_lt_scalar                                                            |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter                                              |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_                                             |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_empty                                        |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_empty_                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_non_contiguous_                              |      1 |      0 |       0 |        1 |
| tests/test_masked_scatter.py                                           | test_accuracy_masked_scatter_non_contiguous_empty_                        |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd                                                            |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_dynamic_shape                                              |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_bias_before_rounding                                       |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_transposed_product_exact_bias                              |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_panel_rounding                                             |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_bias_after_cross_panel_cancellation                        |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_empty_k_bias_zero_sign                                     |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_shared_storage                                             |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_large_grid_stride                                          |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_invalid_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_negative_views                                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_tied_maxima                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_expanded_grad                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_with_indices_backward_entry                      |      1 |      0 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_empty_rows                                             |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_argument_errors                                       |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_rejects_bool_arguments                                |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory                                                           |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_registered_on_composite_key                               |      1 |      0 |       0 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_preserves_already_pinned_storage                          |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_rejects_inverted_interval                                     |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_rejects_out_of_bounds_interval                                |      1 |      0 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_empty_tensor_is_a_no_op                                       |      1 |      0 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                               | test_replication_pad3d_backward_rejects_mismatched_leading_shape          |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_invalid_reduce                                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_invalid_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_out_dtype_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_set_.py                                                     | test_set_default                                                          |      1 |      0 |       0 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_wide_integer_columns                                       |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_strided_out_dispatch                                       |      0 |      0 |       1 |        1 |
| tests/kunlunxin/test_msort_kl3.py                                      | test_msort_kl3_column_batches                                             |      0 |      0 |       1 |        1 |
| tests/test_abs.py                                                      | test_abs_backward_fused_kernel_count                                      |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_complex                                                          |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_create_graph                                            |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_fused_kernel_count                                      |      0 |      0 |       1 |        1 |
| tests/test_add.py                                                      | test_add_backward_layout_and_broadcast_precision                          |      0 |      0 |       1 |        1 |
| tests/test_arccosh.py                                                  | test_arccosh_range_fp8                                                    |      0 |      0 |       1 |        1 |
| tests/test_asinh_backward.py                                           | test_asinh_backward_float64                                               |      0 |      0 |       1 |        1 |
| tests/test_asinh_backward.py                                           | test_unary_plan_uses_current_stream_after_warmup                          |      0 |      0 |       1 |        1 |
| tests/test_asinh_backward.py                                           | test_native_cuda_low_precision_rounding_regression                        |      0 |      0 |       1 |        1 |
| tests/test_block_diag_backward.py                                      | test_backward_uses_gems_compute                                           |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_complex                                                   |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_negative_view                                             |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                               | test_cast_Float_sparse                                                    |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_small_gather_single_rhs                               |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_fp64_blocked                                          |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex                                               |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_noncontiguous                                 |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_broadcast                                     |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_small_gather_conditioned                      |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_blocked                                       |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_blocked_conditioned                           |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_lazy_conjugate_upper                          |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_lazy_conjugate_with_all_gems                  |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_out_safe_dtype_cast                                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_function_autograd                                     |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_complex_backward_rejected                             |      0 |      0 |       1 |        1 |
| tests/test_clamp_tensor.py                                             | test_musa_singleton_reversed_bounds_matches_cpu                           |      0 |      0 |       1 |        1 |
| tests/test_clamp_tensor.py                                             | test_musa_inplace_reversed_scalar_bounds_matches_cpu                      |      0 |      0 |       1 |        1 |
| tests/test_constant_pad_nd.py                                          | test_padding_fp64_fill_keeps_scalar_bits                                  |      0 |      0 |       1 |        1 |
| tests/test_conv_depthwise3d_backward.py                                | test_conv_depthwise3d_backward_fp64                                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_attention_forward.py                                  | test_cudnn_attention_forward                                              |      0 |      0 |       1 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64                                                            |      0 |      0 |       1 |        1 |
| tests/test_dist.py                                                     | test_dist_fp64_fractional_p                                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_hygon_alignment                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_native                                        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_empty_table_invalid             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_max                                  |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                                   | test_embedding_bag_backward_iluvatar_masked_indices                       |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2_large_fp32                                              |      0 |      0 |       1 |        1 |
| tests/test_exp2.py                                                     | test_special_exp2_sdnn_boundary                                           |      0 |      0 |       1 |        1 |
| tests/test_full.py                                                     | test_full_float64_preserves_scalar_bits                                   |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_bin_edge_precision                      |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_zero_total                      |      0 |      0 |       1 |        1 |
| tests/test_histogramdd_from_bin_tensors.py                             | test_histogramdd_from_bin_tensors_density_signed_weights                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_cross.py                                             | test_linalg_cross_conjugated_view                                         |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander_complex                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_vander.py                                            | test_linalg_vander_with_N_complex                                         |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                                    | test_log1p_float8                                                         |      0 |      0 |       1 |        1 |
| tests/test_log1p.py                                                    | test_log1p_backward_fused_kernel_count                                    |      0 |      0 |       1 |        1 |
| tests/test_masked_scatter.py                                           | test_evas_masked_scatter_capture_bounds                                   |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_strided_other                                              |      0 |      0 |       1 |        1 |
| tests/test_matmuladd.py                                                | test_matmuladd_strided_input                                              |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_channels_last_3d                        |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_float64                                 |      0 |      0 |       1 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_large_tile_grid                                        |      0 |      0 |       1 |        1 |
| tests/test_multiply.py                                                 | test_multiply_low_precision_fp8                                           |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cuda_complex                                          |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cuda_paths                                            |      0 |      0 |       1 |        1 |
| tests/test_pin_memory.py                                               | test_pin_memory_musa_input_ids                                            |      0 |      0 |       1 |        1 |
| tests/test_poisson_backward.py                                         | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_random_.py                                                  | test_random_float64_default_range                                         |      0 |      0 |       1 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_empty_rows                                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                                     | test_scaled_grouped_mm_v2                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                                     | test_scaled_grouped_mm_v2_tensor_wise                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                                     | test_scaled_grouped_mm_v2_out_dtype_default                               |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                                     | test_scaled_grouped_mm_v2_use_fast_accum                                  |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                                     | test_scaled_grouped_mm_v2_rejects_bias                                    |      0 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                                     | test_scaled_grouped_mm_v2_matches_native                                  |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_inplace_extrema_special_values                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_sum_contention                                        |      0 |      0 |       1 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_amin_nan_layout                                       |      0 |      0 |       1 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_large_half_scatter                      |      0 |      1 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_public_entry                            |      0 |      1 |       0 |        1 |
| tests/test_max_pool3d_backward.py                                      | test_accuracy_max_pool3d_backward_unbatched                               |      0 |      1 |       0 |        1 |
| tests/test_mish.py                                                     | test_mish                                                                 |      0 |      1 |       0 |        1 |
| tests/test_mish.py                                                     | test_mish_                                                                |      0 |      1 |       0 |        1 |
| tests/test_mish.py                                                     | test_mish_backward                                                        |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode                                                                 |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_repeated_values                                                 |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_byte_boundaries                                                 |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_run_boundaries                                                  |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_adjacent_values                                                 |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_many_rows                                                       |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_histogram_launch_boundary                                       |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_byte_histogram_launch_boundary                                  |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_small_rows_launch_boundary                                      |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_histogram16_batch_boundary                                      |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_large_radix_launch_boundary                                     |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_ascend_dispatch                                                 |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_autograd                                               |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_matches_value_selecting_helper                         |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_gradient_attribution                                   |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_repeated_values                                        |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_expanded_grad                                          |      0 |      1 |       0 |        1 |
| tests/test_mode.py                                                     | test_mode_backward_dim0_noncontiguous                                     |      0 |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply                                                             |      0 |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply_scalar                                                      |      0 |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply_low_precision                                               |      0 |      1 |       0 |        1 |
| tests/test_multiply.py                                                 | test_multiply_scalar_low_precision                                        |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian                                                            |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_large_flat                                                 |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_hygon_flat_above_block_limit                               |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim                                                        |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_large_radix_path                                           |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_all_nan_rows                                               |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_non_contiguous                                             |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out                                                        |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values                                                 |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_large_int                                       |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_non_contiguous_out                              |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_empty                                                      |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out_empty                                                  |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_empty                                                  |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_bool_unsupported                                           |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_byte_boundaries                                            |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_out_byte_boundaries                                        |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_byte_boundaries                                        |      0 |      1 |       0 |        1 |
| tests/test_nanmedian.py                                                | test_nanmedian_dim_values_byte_boundaries                                 |      0 |      1 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                               | test_backward                                                             |      0 |      1 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                               | test_dispatch_and_compute                                                 |      0 |      1 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                               | test_saved_hooks_and_fresh_data                                           |      0 |      1 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                               | test_nondefault_stream                                                    |      0 |      1 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                               | test_empty_normalized_dimension                                           |      0 |      1 |       0 |        1 |
| tests/test_native_layer_norm_backward.py                               | test_strided_layer_norm_gradients                                         |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_basic                      |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_dtype_error                |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_dim_error                  |      0 |      1 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy                                         |      0 |      1 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy_oversized_tail                          |      0 |      1 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_backward                                                             |      0 |      1 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_dispatch_and_compute                                                 |      0 |      1 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_saved_hooks_and_fresh_data                                           |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_dtypes                                                |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cases                                                 |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_non_contiguous                                        |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_out                                                   |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_paths                                          |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_sparse_group_fallback                          |      0 |      1 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_bfloat16_special_values                        |      0 |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                                            | test_normed_cumsum                                                        |      0 |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                                            | test_normed_cumsum_output_is_normalized                                   |      0 |      1 |       0 |        1 |
| tests/test_ones_like.py                                                | test_ones_like                                                            |      0 |      1 |       0 |        1 |
| tests/test_ones_like.py                                                | test_ones_like_empty                                                      |      0 |      1 |       0 |        1 |
| tests/test_pad_enum.py                                                 | test__pad_enum_constant                                                   |      0 |      1 |       0 |        1 |
| tests/test_pad_enum.py                                                 | test__pad_enum_reflect                                                    |      0 |      1 |       0 |        1 |
| tests/test_pad_enum.py                                                 | test__pad_enum_replicate                                                  |      0 |      1 |       0 |        1 |
| tests/test_pad_enum.py                                                 | test__pad_enum_circular                                                   |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_backward                                                             |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_dispatch_and_compute                                                 |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_saved_hooks_and_fresh_data                                           |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_ownership                                              |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_gradient_is_dense_writable_and_fresh                            |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_input_value_mutation_does_not_invalidate_zero_derivative             |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_inference_has_no_backward_plan_or_saved_input                        |      0 |      1 |       0 |        1 |
| tests/test_poisson_backward.py                                         | test_zero_backward_active_backend_stream                                  |      0 |      1 |       0 |        1 |
| tests/test_prelu.py                                                    | test_prelu                                                                |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_float_default_range                                           |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_integer_default_range                                         |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_bool_default_range                                            |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_float_bounded                                                 |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_integer_bounded                                               |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_float_to_only                                                 |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_covers_every_value_of_small_interval                          |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_matches_reference_moments                                     |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_float_endpoints_are_rounded                                   |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_int32_full_int32_interval                                     |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_int64_wide_interval                                           |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_int64_full_int64_interval                                     |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_non_contiguous_tensor                                         |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_tail_shapes                                                   |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_consecutive_calls_advance_generator                           |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_wide_interval_consecutive_calls_advance_generator             |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_uses_the_supplied_generator                                   |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_from_                                                         |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_from_without_to                                               |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_to_                                                           |      0 |      1 |       0 |        1 |
| tests/test_random_.py                                                  | test_random_to_integer                                                    |      0 |      1 |       0 |        1 |
| tests/test_reflection_pad1d_backward.py                                | test_reflection_pad1d_backward                                            |      0 |      1 |       0 |        1 |
| tests/test_relu6_.py                                                   | test_relu6_                                                               |      0 |      1 |       0 |        1 |
| tests/test_replication_pad3d_backward.py                               | test_replication_pad3d_backward                                           |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm                                                             |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_pitched_rows                                                |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_compact_fallback                                            |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_ascend_core_dim_boundary                                    |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_ascend_core_dim_capped                                      |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_ascend_small_shapes                                         |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_ascend_review_empty                                         |      0 |      1 |       0 |        1 |
| tests/test_rms_norm.py                                                 | test_rms_norm_ascend_review_weight_gradient                               |      0 |      1 |       0 |        1 |
| tests/test_rot90.py                                                    | test_rot90                                                                |      0 |      1 |       0 |        1 |
| tests/test_rot90.py                                                    | test_rot90_spec_grid                                                      |      0 |      1 |       0 |        1 |
| tests/test_rot90.py                                                    | test_rot90_dims_high_rank                                                 |      0 |      1 |       0 |        1 |
| tests/test_rot90.py                                                    | test_rot90_dims_general                                                   |      0 |      1 |       0 |        1 |
| tests/test_rrelu_with_noise_functional.py                              | test_rrelu_with_noise_functional                                          |      0 |      1 |       0 |        1 |
| tests/test_scalar_tensor.py                                            | test_scalar_tensor                                                        |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_prod_launch_boundary                                  |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce                                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_                                                      |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_out                                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_high_dim                                              |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce__high_dim                                             |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_out_high_dim                                          |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_high_dim_active_prefix                                |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce__high_dim_active_prefix                               |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_out_high_dim_active_prefix                            |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_5d_canonical_gate                                     |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_empty                                                 |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce__empty                                                |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_out_empty                                             |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_noncontiguous                                         |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_high_contention                                       |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_nan                                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_prod_nan                                              |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_prod_partial_blocks                                   |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_inplace_prod_partial_blocks                           |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_out_prod_partial_blocks                               |      0 |      1 |       0 |        1 |
| tests/test_scatter_reduce_two.py                                       | test_scatter_reduce_two_                                                  |      0 |      1 |       0 |        1 |
| tests/test_set_.py                                                     | test_set_source_tensor                                                    |      0 |      1 |       0 |        1 |
| tests/test_set_.py                                                     | test_set_source_tensor_storage_offset                                     |      0 |      1 |       0 |        1 |
| tests/test_sin.py                                                      | test_sin                                                                  |      0 |      1 |       0 |        1 |
| tests/test_sin.py                                                      | test_sin_                                                                 |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                           |    499 |    154 |      77 |      730 |
|                       filepath                       |                            function                            | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_slogdet.py                                | test_slogdet                                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_near_singular_scaled                              |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_scaled_identity                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_singular                                          |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_1x1                                               |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_matrix                                      |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_empty_batch                                       |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_multi_dim_batch                                   |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_non_contiguous                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_nan_inf                                           |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_invalid_inputs                                    |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_backward                                          |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_batched_backward                                  |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_identity                                          |      1 |       0 |        1 |
| tests/test_soft_margin_loss.py                       | test_soft_margin_loss                                          |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward                                     |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_matches_native_autograd             |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_broadcast                           |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_expanded_grad                       |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_large_vector_bias                   |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_needs_input_grad                    |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_zero_scalars                        |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_dispatch                            |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_empty_pattern                       |      1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_inference_unchanged                 |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe                                  |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_hybrid                           |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_skips_index_validation           |      1 |       0 |        1 |
| tests/test_special_entr.py                           | test_special_entr                                              |      1 |       0 |        1 |
| tests/test_special_i1.py                             | test_special_i1                                                |      1 |       0 |        1 |
| tests/test_special_i1.py                             | test_special_i1_out                                            |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp                                         |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_multi_dim                               |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_single_element                          |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_large_values                            |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_negative_large_values                   |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_all_negative_inf                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_zeros                                   |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                      | test_special_logsumexp_extreme_mixed                           |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy                                     |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_different_dims                      |      1 |       0 |        1 |
| tests/test_split_with_sizes_copy.py                  | test_split_with_sizes_copy_edge_cases                          |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma                                            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_statistics                                 |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_randomness                                 |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_tiny_alpha                                 |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_reproducible                     |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_non_floating                       |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_advances_state                   |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_native_autograd_contract                   |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward                                   |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_enters_custom_function            |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_noncontiguous_and_expanded_grad   |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_small_alpha_taylor_branch         |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_empty_and_scalar                  |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_needs_input_grad                  |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_backward_first_order_only                  |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum                                                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_full_reduction_fp16_partial_overflow              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_large_ascend_reduction_tile                           |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_ascend_grid_stride                                    |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim                                                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out                                               |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_out                                                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_launch_grid_limit                                     |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_output_does_not_launch                      |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_real_core_dim_limit                               |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_forced_grid_stride                                |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_grid_stride_noncontiguous_dtype                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_broadcast_gradient_core_dim                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_full_reduction_forced_grid_stride                     |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_empty_review                                      |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_empty_review                                          |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_out_noncontiguous_review                              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_partial_precision_review                              |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_bool_counts_true                                  |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_narrow_int_accumulates_in_int64                   |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_reduction_half_partial_accumulation                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_reduction_sum_out_resize_and_stride                       |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_reduction_empty_reduction_identity                        |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_out_preserves_strided_buffer                      |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_fractional_cast                             |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_sum_across_tiles                            |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_sum_strided_out                             |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_optional_dimension                                |      1 |       0 |        1 |
| tests/test_sum.py                                    | test_sum_dim_optional_dimension_gradient                       |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take                                                      |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out                                                  |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_negative_index                                       |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_of_bounds                                        |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_noncontiguous                                    |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_resizes_empty_tensor                             |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_out_rejects_mismatched_dtype                         |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_empty                                                |      1 |       0 |        1 |
| tests/test_take.py                                   | test_take_multidim_index                                       |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_covers_every_primitive_the_ops_call          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_reports_only_absent_names                |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_accepts_var_keyword                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unreadable_signature_defers              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unwraps_triton_builtins                  |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_honours_the_environment_opt_out                     |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_disabled_spellings                                    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_not_disabled_by_other_values                          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_reports_a_reason_when_unavailable                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_handles_runtime_error_from_tle_getattr              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_is_recognised_by_module_and_name            |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_unrelated_errors_are_not_compile_errors                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_recognised_through_a_subclass               |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_distinguishes_the_deepest_frame      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_ignores_unrelated_exception_types    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_helpers_agree_with_each_other                        |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_is_a_power_of_two_within_bounds                 |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_never_returns_zero_for_an_overwide_row          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_shrinks_as_live_tiles_grow                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_matches_triton_above_zero                       |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_documented_difference_at_zero                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates                                         |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates_on_an_empty_index                       |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                     | test_to_sparse_backward_sparse_grad                            |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                     | test_to_sparse_backward_dense_grad                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices                                              |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices                                              |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_default_options                              |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_default_options                              |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_sparse_int64_extremes                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_sparse_int64_extremes                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_far_offset_fast_paths                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_far_offset_fast_paths                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_int32_emitted_value_boundary                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_int32_emitted_value_boundary                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_unrepresentable_int32_value          |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_unrepresentable_int32_value          |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_invalid_arguments                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_invalid_arguments                            |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_size_overflow                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_size_overflow                        |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_tril_indices_rejects_allocation_size_overflow             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                     | test_triu_indices_rejects_allocation_size_overflow             |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward                                            |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_end_to_end                                 |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_end_to_end_backward_node                   |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_expanded_grad                              |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_noncontiguous                              |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_empty                                      |      1 |       0 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_expanded_gradient                          |      1 |       0 |        1 |
| tests/test_uniform_.py                               | test_uniform_                                                  |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_acc_false                                |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_acc_true                                 |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_index_dtype                              |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_error_all_none                           |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_error_too_many_indices                   |      1 |       0 |        1 |
| tests/test_unsafe_index_put.py                       | test_unsafe_index_put_mixed_none_and_tensor                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_layout                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_impulse                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_resize                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_invalid                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_out_error                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_deterministic                 |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_nonfinite_cpu_reference       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_extreme_positive_scale        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward                               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_contiguous         |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_channels_last_tiles           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_strided_tiles                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_cpu_legacy_reference          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_native_device_scales          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_scale_contract                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_scale_contract     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_resize             |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_grad_input_mismatch           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_invalid                       |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_requires_positive_scales      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_deterministic                 |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_accumulates_fp32              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_int64_address                 |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_direct                                    |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_end_to_end                                |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_bridge_wired                              |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_sparse_seed_cotangent                     |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_noncontiguous_grad                        |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_hybrid_dense_dims                         |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_empty                                     |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_rejects_non_coo                           |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_coo_skips_override_on_capture_failure              |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_preserves_native_autograd_for_non_coo     |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_backward_keeps_coo_hybrid_on_bridge                |      1 |       0 |        1 |
| tests/test_values_backward.py                        | test_values_forward_unchanged                                  |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_fresh_tensor                                      |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_bumps_on_inplace_ops                              |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_inplace_under_no_grad                             |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_views_share_base_counter                          |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_noncontiguous_and_strided_views                   |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_dtype_sweep                                       |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_sparse_layouts                                    |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_inference_mode_raises                             |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_meta_tensor                                       |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_matches_reference_table                           |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_dispatch_sentinel_composite_key                   |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_disjoint_from_native_neighbors                    |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_non_tensor_input                                  |      1 |       0 |        1 |
| tests/test_version.py                                | test_version_bump_sequence_matches_native                      |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_                                                    |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_special_values_                                     |      1 |       0 |        1 |
| tests/test_xlogy_.py                                 | test_xlogy_tensor_scalar_                                      |      1 |       0 |        1 |
| tests/test_slogdet.py                                | test_slogdet_complex                                           |      0 |       1 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large                                             |      0 |       1 |        1 |
| tests/test_slogdet.py                                | test_slogdet_large_1025                                        |      0 |       1 |        1 |
| tests/test_sparse_addmm_backward.py                  | test_sparse_addmm_backward_single_kernel_attribution           |      0 |       1 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py               | test_sparse_csc_tensor_unsafe_dtype                            |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai                                           |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_small_int                                 |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_rejects_fp8                               |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_out                                       |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_out_small_int                             |      0 |       1 |        1 |
| tests/test_special_airy_ai.py                        | test_special_airy_ai_out_rejects_fp8                           |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w                    |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_non_finite         |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_n_out_of_range     |      0 |       1 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_float64                            |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_strided_out                                      |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_non_inner_tiles                                  |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_out_alias                                        |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_review_reduction_complex_public_contract                  |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_review_sum_complex_out_public                             |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_explicit_bool_sum_complex_raw_storage                     |      0 |       1 |        1 |
| tests/test_sum.py                                    | test_evas_sum_float_to_integer                                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_keywords_exist_in_this_build                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_degrades_on_compile_error_and_memoizes               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_propagates_a_real_bug                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_strict_mode_raises_instead_of_degrading                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_passes_arguments_through_and_returns_the_fast_result |      0 |       1 |        1 |
| tests/test_trunc_backward.py                         | test_trunc_backward_kernel_ran                                 |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_fp64_opmath                   |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected        |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_preserves_fp64                |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_uint8                         |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_iluvatar_rejects_fp64         |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py            | test_upsample_nearest2d_backward_klx_wide_axis_boundary        |      0 |       1 |        1 |
| tests/test_values_backward.py                        | test_values_backward_lazy_negative                             |      0 |       1 |        1 |
| tests/test_values_backward.py                        | test_values_backward_complex_negative_view                     |      0 |       1 |        1 |
| tests/test_values_backward.py                        | test_values_backward_kernel_ran                                |      0 |       1 |        1 |
| TOTAL                                                |                                                                |    209 |      37 |      246 |
