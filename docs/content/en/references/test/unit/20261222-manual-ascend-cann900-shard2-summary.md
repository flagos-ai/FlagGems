|                         filepath                          |                                  function                                   | passed | skipped | xfailed | SUBTOTAL |
| --------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | ------: | ------: | -------: |
| tests/core/test_benchmark_recording.py                    | test_supported_timings_survive_partial_skips                                |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_later_parameter_cannot_hide_failure                                    |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_teardown_failure_overrides_successful_call                             |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_all_skipped_parameters_remain_skipped                                  |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_reference_only_reporting_is_unchanged                                  |      1 |       0 |       0 |        1 |
| tests/core/test_benchmark_recording.py                    | test_recording_disabled_leaves_results_untouched                            |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_preserves_values_and_metadata                               |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_observes_view_values_without_mutation                       |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_changed_values                                      |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_shape                                         |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_dtype                                         |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_rejects_wrong_device                                        |      1 |       0 |       0 |        1 |
| tests/core/test_value_comparison.py                       | test_comparison_allows_host_only_contracts                                  |      1 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_replay_uses_fixed_retry_count                          |      1 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_vendor_backend_uses_graph_replay                       |      1 |       0 |       0 |        1 |
| tests/flagtune/test_official_triton_benchmark_protocol.py | test_official_triton_unsupported_replay_falls_back_to_event                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual                                                    |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_alias                                              |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_level                                              |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_non_float_dtypes                                   |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_no_active_level                                    |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_shape_mismatch                                     |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_non_contiguous                                     |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_double_dual_rejected                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_dispatch_stability                                 |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_requires_grad_primal                               |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_reentry_guard_requires_inference_mode              |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_inference_mode                                     |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override             |      1 |       0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_registration_wiring                                |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_non_dual                                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_level_ignored_for_non_dual                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_non_contiguous                                   |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_offset_and_expanded                              |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_transposed                                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_level0                                      |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_invalid_level_for_dual                           |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_level_is_scoped                             |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_strided                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_requires_grad                                    |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_no_grad_mode                                     |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_inference_tensor                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_mutation_through_view                            |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_mutation_through_tangent                         |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dispatch_stability                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_return_structure                                 |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_vf_binding                                       |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_dual_dtype_behavior                              |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_empty_and_size_one                               |      1 |       0 |       0 |        1 |
| tests/test__unpack_dual.py                                | test_accuracy__unpack_dual_registry_wiring                                  |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_forward                                   |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_forward_no_indices                        |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_int_output_size                           |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_nan                                       |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_ties                                      |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_all_negative                              |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_mixed_sign                                |      1 |       0 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_all_zero                                  |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv                                                                |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_out                                                            |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward                                                       |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_registered_dispatch                                   |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_broadcast                                             |      1 |       0 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_single_input                                          |      1 |       0 |       0 |        1 |
| tests/test_addr_.py                                       | test_addr_                                                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin                                                                   |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_                                                                  |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward                                                          |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_ties                                                     |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_registered_dispatch                                      |      1 |       0 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_noncontiguous_and_nan                                    |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange                                                                 |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_dtype_inference                                           |      1 |       0 |       0 |        1 |
| tests/test_arange_start.py                                | test_arange_start_float_args_follow_default_dtype                           |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax                                                                 |      1 |       0 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_non_inner_padding                                               |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_shapes                                                  |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_layouts                                                 |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_special_values                                          |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_retain_and_accumulate                                   |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_saved_input_version                                     |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_no_grad                                                 |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_half_rounding_boundary                                  |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_double_backward_matches_native                          |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_no_torch_compute                                        |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_registered_dispatch                                     |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_                                                        |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward__leaf_error_preserves_input                             |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_backward_real_dispatch                                                 |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_backward_uses_gems_compute                                             |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_inplace_saved_version_is_checked                                       |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_unary_plan_consumes_fresh_gradients_and_saved_hook_layout              |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_recursive_higher_derivatives_match_native                              |      1 |       0 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_conjugate_imaginary_loss                                               |      1 |       0 |       0 |        1 |
| tests/test_atleast_3d.py                                  | test_atleast_3d                                                             |      1 |       0 |       0 |        1 |
| tests/test_atleast_3d.py                                  | test_atleast_3d_nan_inf                                                     |      1 |       0 |       0 |        1 |
| tests/test_batch_norm_backward_reduce.py                  | test_accuracy_batch_norm_backward_reduce                                    |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_bernoulli_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_backward_real_dispatch                                                 |      1 |       0 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_bernoulli_zero_vjp_does_not_read_upstream                              |      1 |       0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                          | test_bitwise_and_scalar                                                     |      1 |       0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                          | test_bitwise_and_scalar_                                                    |      1 |       0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                           | test_bitwise_or_tensor                                                      |      1 |       0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                           | test_bitwise_or_tensor_                                                     |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm                                                                    |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out                                                                |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_dimensions                                                   |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out_empty_dimensions                                               |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_dimensions_reject_mismatch                                   |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_inner_dimension                                              |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_out_preserves_selected_storage                                     |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_rejects_out_of_incompatible_dtype                                  |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_launch_grid_above_z_limit                                          |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_preserves_backend_keyword_arguments                                |      1 |       0 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_empty_expanded_output                                              |      1 |       0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half                                                              |      1 |       0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_strided                                                      |      1 |       0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_special_values                                               |      1 |       0 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_autograd                                                     |      1 |       0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_ceil_backward                                                          |      1 |       0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_backward_real_dispatch                                                 |      1 |       0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_backward_uses_gems_compute                                             |      1 |       0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_zero_backward_results_are_independent                                  |      1 |       0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_zero_backward_accumulates_into_existing_leaf_grad                      |      1 |       0 |       0 |        1 |
| tests/test_ceil_backward.py                               | test_zero_backward_cached_launch_uses_forward_stream                        |      1 |       0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper                                                  |      1 |       0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_layouts                                          |      1 |       0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_batch_strides                                    |      1 |       0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                       | test_cholesky_solve_helper_empty                                            |      1 |       0 |       0 |        1 |
| tests/test_clone.py                                       | test_clone                                                                  |      1 |       0 |       0 |        1 |
| tests/test_clone.py                                       | test_clone_non_contiguous_values                                            |      1 |       0 |       0 |        1 |
| tests/test_clone.py                                       | test_clone_autograd                                                         |      1 |       0 |       0 |        1 |
| tests/test_clone.py                                       | test_clone_autograd_non_contiguous                                          |      1 |       0 |       0 |        1 |
| tests/test_clone.py                                       | test_clone_ascend_large_shapes                                              |      1 |       0 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_rejects_real_grad                                     |      1 |       0 |       0 |        1 |
| tests/test_conv1d.py                                      | test_conv1d                                                                 |      1 |       0 |       0 |        1 |
| tests/test_conv1d.py                                      | test_conv1d_padding                                                         |      1 |       0 |       0 |        1 |
| tests/test_conv1d.py                                      | test_conv1d_dilation                                                        |      1 |       0 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_rejects_triplet_hyperparameters                       |      1 |       0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_2d                                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_2d_dilation                                           |      1 |       0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_1d                                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_3d                                                    |      1 |       0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_invalid_padding                                       |      1 |       0 |       0 |        1 |
| tests/test_convolution_mode.py                            | test_convolution_mode_same_strided_raises                                   |      1 |       0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward                                                          |      1 |       0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward_expanded_grad                                            |      1 |       0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward_noncontiguous_input                                      |      1 |       0 |       0 |        1 |
| tests/test_cosh_backward.py                               | test_cosh_backward_empty                                                    |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_posdim                                                   |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_posdim_with_nan                                          |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_posdim_bool                                              |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_negdim                                                   |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_negdim_with_nan                                          |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_negdim_bool                                              |      1 |       0 |       0 |        1 |
| tests/test_cummax_helper.py                               | test_cummax_helper_dim0                                                     |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad                                                                |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_                                                               |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out                                                            |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out_byte                                                       |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_value_ranges                                                   |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad__value_ranges                                                  |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out_value_ranges                                               |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_params                                                         |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_out_params                                                     |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_broadcast                                                      |      1 |       0 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_byte                                                           |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy                                                          |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_int                                                      |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_low_precision                                            |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_empty                                                    |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_single_element                                           |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_value_ranges                                             |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_params                                                   |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_broadcast                                                |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_ascend_strided_copy                                      |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_ascend_storage_word_views                                |      1 |       0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_ascend_grid_stride                                       |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_coo                                                      |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_matches_indices_formula                                  |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_unsupported_layouts_raise                                |      1 |       0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_dispatch_stability                                       |      1 |       0 |       0 |        1 |
| tests/test_dropout_.py                                    | test_dropout_                                                               |      1 |       0 |       0 |        1 |
| tests/test_dropout_.py                                    | test_dropout__noop                                                          |      1 |       0 |       0 |        1 |
| tests/test_embedding.py                                   | test_embedding                                                              |      1 |       0 |       0 |        1 |
| tests/test_embedding.py                                   | test_embedding_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_matches_reference                                 |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_long_bags                                         |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_invalid_indices                                   |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_fp32_coefficients                                 |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_direct_table_operand                              |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_column_major_grad_output                          |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_noncontiguous_inputs                              |      1 |       0 |       0 |        1 |
| tests/test_embedding_spmdm_grad.py                        | test_embedding_spmdm_grad_validation                                        |      1 |       0 |       0 |        1 |
| tests/test_euclidean_dist.py                              | test_euclidean_dist                                                         |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine                             |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_grad_factor                 |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask                     |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries          |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out                 |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous       |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty               |      1 |       0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py   | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams              |      1 |       0 |       0 |        1 |
| tests/test_full_like.py                                   | test_full_like                                                              |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rng_bridge_build_failure                                 |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_python_reservation_matches_native                        |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_python_reservation_contract                              |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout                                                          |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_layout                                                   |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_replay_and_independence                        |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_word_increment                                 |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_counter_carry                                  |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_generator_offset_overflow_leaves_state_unchanged         |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_default_generator_replay                                 |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_empty_default_rng                                        |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rejects_nonfloating_dtype                                |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rejects_wrong_generator_device                           |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_concurrent_generator_reservations                        |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_aten_autograd_uses_gems                                  |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_checkpoint_replays_default_rng                           |      1 |       0 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_special_values                                           |      1 |       0 |       0 |        1 |
| tests/test_gcd_.py                                        | test_gcd_                                                                   |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler                                                           |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_oh_ne_iw                                                  |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_nearest_half_integer                                      |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_dim_one_reflection                                        |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_5d                                                        |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_5d_varied_output                                          |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_non_contiguous                                            |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_out_of_range_grid                                         |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_empty_output                                              |      1 |       0 |       0 |        1 |
| tests/test_grid_sampler.py                                | test_grid_sampler_error_paths                                               |      1 |       0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell                                                      |      1 |       0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_non_contiguous                                       |      1 |       0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_zero_sized                                           |      1 |       0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_invalid_input                                        |      1 |       0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_autograd_graph                                       |      1 |       0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_keyword_arguments                                    |      1 |       0 |       0 |        1 |
| tests/test_hardsigmoid_backward.py                        | test_hardsigmoid_backward                                                   |      1 |       0 |       0 |        1 |
| tests/test_heaviside.py                                   | test_heaviside_tensor                                                       |      1 |       0 |       0 |        1 |
| tests/test_heaviside.py                                   | test_heaviside_out                                                          |      1 |       0 |       0 |        1 |
| tests/test_hspmm.py                                       | test_hspmm_accuracy                                                         |      1 |       0 |       0 |        1 |
| tests/test_hspmm.py                                       | test_hspmm_non_contiguous                                                   |      1 |       0 |       0 |        1 |
| tests/test_hspmm.py                                       | test_hspmm_uncoalesced_input                                                |      1 |       0 |       0 |        1 |
| tests/test_igamma.py                                      | test_igamma                                                                 |      1 |       0 |       0 |        1 |
| tests/test_im2col_backward.py                             | test_im2col_backward                                                        |      1 |       0 |       0 |        1 |
| tests/test_index_select_backward.py                       | test_index_select_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_index_select_backward.py                       | test_index_select_backward_1d                                               |      1 |       0 |       0 |        1 |
| tests/test_ior_tensor.py                                  | test_ior_tensor                                                             |      1 |       0 |       0 |        1 |
| tests/test_isinf.py                                       | test_isinf                                                                  |      1 |       0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div                                                                 |      1 |       0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div_zero_target                                                     |      1 |       0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div_broadcast                                                       |      1 |       0 |       0 |        1 |
| tests/test_kl_div.py                                      | test_kl_div_functional                                                      |      1 |       0 |       0 |        1 |
| tests/test_less.py                                        | test_less                                                                   |      1 |       0 |       0 |        1 |
| tests/test_less.py                                        | test_less_scalar                                                            |      1 |       0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                             | test_accuracy_lift_fresh_copy                                               |      1 |       0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                             | test_accuracy_lift_fresh_copy_low_precision                                 |      1 |       0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                             | test_accuracy_lift_fresh_copy_empty                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_2x2_kernel                                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_jacobi                                                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_2x2_kernel                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_jacobi                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_trivial                                                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_trivial                                              |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_2x2_low_precision                                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_uplo_upper                                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_jacobi_global                                              |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_ascending_order                                            |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_nonsquare_raises                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_non_contiguous                                             |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh                                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors                                      |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors_2x2                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors_global                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_gradients                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_matches_closed_form_exactly                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_tiled_path_matches_fused                          |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_closed_form                                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_eigenvalue_only                                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_batched                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_uplo                                              |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_uses_autograd_function                            |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_requires_grad_mode                                |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_compute_v_false                                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_trivial                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_non_contiguous_grad                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_expanded_grad                                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_repeated_eigenvalues_non_finite                   |      1 |       0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_single_input                                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_noncontiguous                                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_large                                            |      1 |       0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_conditioning                                     |      1 |       0 |       0 |        1 |
| tests/test_linalg_lstsq_backward.py                       | test_linalg_lstsq_backward_residuals                                        |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_random                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_random_batch                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_large_norm                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_tiny_norm                                            |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_multitile_a6                                         |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_nan                                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_batch_consistency                                    |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_diagonal                                             |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_zero                                                 |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_one_by_one                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_empty                                                |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_non_contiguous                                       |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_errors                                               |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_out                                                  |      1 |       0 |       0 |        1 |
| tests/test_linalg_matrix_exp.py                           | test_linalg_matrix_exp_out_errors                                           |      1 |       0 |       0 |        1 |
| tests/test_linalg_slogdet.py                              | test_linalg_slogdet                                                         |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_2d_with_bias                                                    |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_2d_without_bias                                                 |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_3d_with_bias                                                    |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_1d_with_bias                                                    |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_bias_cancellation                                               |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_nonvector_bias                                                  |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_nonvector_bias_graph                                            |      1 |       0 |       0 |        1 |
| tests/test_linear.py                                      | test_linear_nonvector_bias_cancellation                                     |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward                                                           |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward_direct                                                    |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward_special_values                                            |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward_non_contiguous                                            |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward_permuted_3d                                               |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward_empty                                                     |      1 |       0 |       0 |        1 |
| tests/test_log_backward.py                                | test_log_backward_reused_graph_unaligned_gradient                           |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp                                                              |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_out                                                          |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward                                                     |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_broadcast                                           |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_single_input                                        |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_special_values                                      |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_entry_contract                                      |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_noncontiguous                                       |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_mixed_dtype                                         |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_autograd_broadcast                                  |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_rejects_complex                                     |      1 |       0 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_empty_broadcast                                     |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                       | test_logit                                                                  |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                       | test_logit_                                                                 |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                       | test_logit_out                                                              |      1 |       0 |       0 |        1 |
| tests/test_logit.py                                       | test_logit_out_non_contiguous_out                                           |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH                                                                     |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_non_contiguous                                                      |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_write_through_view                                                  |      1 |       0 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_1d_raises                                                           |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                              | test_masked_softmax_mask_type_2                                             |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                              | test_masked_softmax_mask_type_1                                             |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                              | test_masked_softmax_mask_type_0                                             |      1 |       0 |       0 |        1 |
| tests/test_masked_softmax.py                              | test_masked_softmax_dispatch                                                |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                | test_matrix_power                                                           |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                | test_matrix_power_negative                                                  |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                | test_matrix_power_out                                                       |      1 |       0 |       0 |        1 |
| tests/test_matrix_power.py                                | test_matrix_power_small_k                                                   |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_tensor                                                      |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_scalar                                                      |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_scalar_tensor                                                      |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_scalar_scalar                                                      |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_scalar_int                                                  |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_scalar_int_float_scalar                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_scalar_bool                                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_scalar_scalar_float                                                |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_tensor_                                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_scalar_                                                     |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_tensor_scalar_inplace_tuning                                       |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_broadcast_shape                                                    |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_large_tensor_scalar                                                |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_large_tensor_scalar_dtypes                                         |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_large_tensor_scalar_inplace                                        |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_complex_grid_meta_review                                           |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_complex_grid_stride_review                                         |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_noncontiguous_scalar_allocates_one_output                          |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_runtime_layouts_and_strided_output                                 |      1 |       0 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_inplace_strided_broadcast_once                                     |      1 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                 | test_nan_to_num_                                                            |      1 |       0 |       0 |        1 |
| tests/test_nan_to_num_.py                                 | test_nan_to_num__low_precision                                              |      1 |       0 |       0 |        1 |
| tests/test_ne.py                                          | test_ne                                                                     |      1 |       0 |       0 |        1 |
| tests/test_ne.py                                          | test_ne_scalar                                                              |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_3d                                           |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_2d                                           |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_sum_s                                        |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_cache_invalidation                           |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_ragged_idx                                   |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_3d                                  |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_zero_length                         |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_ragged_idx                          |      1 |       0 |       0 |        1 |
| tests/test_nested_from_padded_tensor.py                   | test_nested_from_padded_tensor_backward_needs_input_grad                    |      1 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_basic                                          |      1 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_batch_sizes                                    |      1 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_with_lengths                                   |      1 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_minmax_seqlen                                  |      1 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_ragged_idx                                     |      1 |       0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                     | test_nested_view_from_jagged_int32_offsets                                  |      1 |       0 |       0 |        1 |
| tests/test_nll_loss2d_forward.py                          | test_nll_loss2d_forward                                                     |      1 |       0 |       0 |        1 |
| tests/test_norm.py                                        | test_norm                                                                   |      1 |       0 |       0 |        1 |
| tests/test_norm.py                                        | test_norm_scalar                                                            |      1 |       0 |       0 |        1 |
| tests/test_norm.py                                        | test_norm_scalaropt_dim                                                     |      1 |       0 |       0 |        1 |
| tests/test_not_equal_.py                                  | test_accuracy_not_equal_                                                    |      1 |       0 |       0 |        1 |
| tests/test_not_equal_.py                                  | test_accuracy_not_equal__low_precision                                      |      1 |       0 |       0 |        1 |
| tests/test_not_equal_.py                                  | test_accuracy_not_equal_scalar_                                             |      1 |       0 |       0 |        1 |
| tests/test_not_equal_.py                                  | test_accuracy_not_equal_scalar__low_precision                               |      1 |       0 |       0 |        1 |
| tests/test_or_tensor.py                                   | test_or_tensor                                                              |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_single                                  |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_multi                                   |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_infers_terminal_total_L                 |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_empty_output                            |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_noncontiguous_dense                     |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_float16_preserves_bits                  |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_validation                              |      1 |       0 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_revalidates_mutated_offsets             |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_with_non_tensor_input                                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_mismatch_input_num1                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_mismatch_input_num2                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_mismatch_input_num3                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_mismatch_output_num                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_missing_input_info                                     |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_no_tensor_inputs1                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_no_tensor_inputs2                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_no_outputs1                                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_no_outputs2                                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_illegal_dtypes                                         |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_function_schema_multiple_outputs                                       |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_without_non_tensor_args                               |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_non_tensor_args                                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_multiple_outputs                                 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_broadcasting                                     |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_broadcasting2                                    |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_predefined_out                                   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_some_predefined_out1                             |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_some_predefined_out2                             |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_bool_input_and_output                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_manual_instantiation                                  |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_nd_buffer                                        |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_nd_buffer_expand                                 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_different_stride_order                           |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_gsl                                                   |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_0d_task                                               |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_zero_sized_task_unary                                 |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_zero_sized_task_binary                                |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_multithread                                      |      1 |       0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_real_inputs_bypass                                             |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                         | test_pow_tensor_tensor                                                      |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                         | test_pow_tensor_tensor_                                                     |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                         | test_pow_tensor_scalar                                                      |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                         | test_pow_tensor_scalar_                                                     |      1 |       0 |       0 |        1 |
| tests/test_pow.py                                         | test_pow_scalar                                                             |      1 |       0 |       0 |        1 |
| tests/test_range.py                                       | test_range                                                                  |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward                                              |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_3d                                           |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_edge                                  |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_dynamic                               |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_large_grid                            |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_invalid_padding                       |      1 |       0 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py                   | test_reflection_pad2d_backward_ascend_cancellation                          |      1 |       0 |       0 |        1 |
| tests/test_repeat.py                                      | test_repeat                                                                 |      1 |       0 |       0 |        1 |
| tests/test_repeat.py                                      | test_repeat_backward                                                        |      1 |       0 |       0 |        1 |
| tests/test_repeat.py                                      | test_repeat_backward_zero_repeat                                            |      1 |       0 |       0 |        1 |
| tests/test_repeat.py                                      | test_repeat_backward_registered_dispatch                                    |      1 |       0 |       0 |        1 |
| tests/test_repeat.py                                      | test_repeat_backward_noncontiguous                                          |      1 |       0 |       0 |        1 |
| tests/test_resize.py                                      | test_resize                                                                 |      1 |       0 |       0 |        1 |
| tests/test_resize.py                                      | test_resize_                                                                |      1 |       0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                         | test_rms_norm_w8a16_int8                                                    |      1 |       0 |       0 |        1 |
| tests/test_rms_norm_w8a16_int8.py                         | test_rms_norm_w8a16_int8_ragged_shapes                                      |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_csc                                                   |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_bsc                                                   |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_batched                                               |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_wrong_layout                                          |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out                                                   |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_non_contiguous                                    |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_resize                                            |      1 |       0 |       0 |        1 |
| tests/test_row_indices_copy.py                            | test_row_indices_copy_out_dtype_mismatch_raises                             |      1 |       0 |       0 |        1 |
| tests/test_rsqrt.py                                       | test_rsqrt                                                                  |      1 |       0 |       0 |        1 |
| tests/test_rsqrt.py                                       | test_rsqrt_                                                                 |      1 |       0 |       0 |        1 |
| tests/test_rsqrt.py                                       | test_rsqrt_backward                                                         |      1 |       0 |       0 |        1 |
| tests/test_rsqrt.py                                       | test_rsqrt_backward_registered_dispatch                                     |      1 |       0 |       0 |        1 |
| tests/test_rsqrt.py                                       | test_rsqrt_backward_noncontiguous                                           |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math                                      |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_gqa                                  |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_positional_dropout_mask_gqa          |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_broadcast_heads                      |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_legacy_positional_scale              |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_empty_heads                          |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_empty_heads_invalid_broadcast        |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_empty_grid                           |      1 |       0 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_scaled_dot_product_attention_math_invalid_gqa                          |      1 |       0 |       0 |        1 |
| tests/test_scaled_softmax.py                              | test_scaled_softmax_forward                                                 |      1 |       0 |       0 |        1 |
| tests/test_scaled_softmax.py                              | test_scaled_softmax_backward                                                |      1 |       0 |       0 |        1 |
| tests/test_select_scatter.py                              | test_select_scatter                                                         |      1 |       0 |       0 |        1 |
| tests/test_select_scatter.py                              | test_select_scatter_with_self_overlapping_input                             |      1 |       0 |       0 |        1 |
| tests/test_signbit.py                                     | test_signbit                                                                |      1 |       0 |       0 |        1 |
| tests/test_signbit.py                                     | test_signbit_out                                                            |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet                                                                |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_near_singular_scaled                                           |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_scaled_identity                                                |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_singular                                                       |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_1x1                                                            |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_empty_matrix                                                   |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_empty_batch                                                    |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_multi_dim_batch                                                |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_non_contiguous                                                 |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_nan_inf                                                        |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_invalid_inputs                                                 |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_backward                                                       |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_batched_backward                                               |      1 |       0 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_identity                                                       |      1 |       0 |       0 |        1 |
| tests/test_soft_margin_loss.py                            | test_soft_margin_loss                                                       |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward                                                  |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_matches_native_autograd                          |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_broadcast                                        |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_needs_input_grad                                 |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_zero_scalars                                     |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_dispatch                                         |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_empty_pattern                                    |      1 |       0 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_inference_unchanged                              |      1 |       0 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                    | test_sparse_csc_tensor_unsafe                                               |      1 |       0 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                    | test_sparse_csc_tensor_unsafe_hybrid                                        |      1 |       0 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                    | test_sparse_csc_tensor_unsafe_skips_index_validation                        |      1 |       0 |       0 |        1 |
| tests/test_special_airy_ai.py                             | test_special_airy_ai                                                        |      1 |       0 |       0 |        1 |
| tests/test_special_airy_ai.py                             | test_special_airy_ai_out                                                    |      1 |       0 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_dense_transpose_detection_matches_torch                                |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_fp16_router_gemm_uses_ppu                                              |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_fp16_nt_router_gemm_without_aiu                                        |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_mm_reuses_column_major_gemv                                            |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_addmm_column_major_gemv_split_k                                        |      0 |       1 |       0 |        1 |
| tests/ppu/test_mm_dispatch.py                             | test_split_reducer_uses_this_launch_metadata_without_rebuilding_configs     |      0 |       1 |       0 |        1 |
| tests/test_act_quant.py                                   | test_act_quant_triton                                                       |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_fused_kernel_count                                    |      0 |       1 |       0 |        1 |
| tests/test_addcdiv.py                                     | test_addcdiv_backward_fp64_denominator                                      |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_fp8_full_reduction                                                |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                        | test_amin__fp8_full_reduction                                               |      0 |       1 |       0 |        1 |
| tests/test_amin.py                                        | test_amin_backward_single_kernel                                            |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_all_nan_full_vocab                                              |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_all_nan_mid_vocab                                               |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_partial_nan_is_in_range                                         |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_small_n_all_nan_is_in_range                                     |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_metax_wide_last_dim                                             |      0 |       1 |       0 |        1 |
| tests/test_argmax.py                                      | test_argmax_metax_wide_fallback                                             |      0 |       1 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_asinh_backward_float64                                                 |      0 |       1 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_unary_plan_uses_current_stream_after_warmup                            |      0 |       1 |       0 |        1 |
| tests/test_asinh_backward.py                              | test_native_cuda_low_precision_rounding_regression                          |      0 |       1 |       0 |        1 |
| tests/test_bernoulli_backward.py                          | test_backward_uses_gems_compute                                             |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8                                                           |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_graph                                             |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_channel_layouts                                           |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_large_stride                                              |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_dispatch_graph                                            |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_bmm_w8a8_fp8_empty_channel                                             |      0 |       1 |       0 |        1 |
| tests/test_bmm.py                                         | test_mthreads_bmm_large_batch_routes_to_flattened_fma                       |      0 |       1 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_layout                                               |      0 |       1 |       0 |        1 |
| tests/test_cast_Half.py                                   | test_cast_Half_complex_noncontiguous_grad                                   |      0 |       1 |       0 |        1 |
| tests/test_clone.py                                       | test_clone_preserve_format_layout                                           |      0 |       1 |       0 |        1 |
| tests/test_clone.py                                       | test_clone_under_torch_compile                                              |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_broadcast                                             |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward                                                       |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_matches_parts                                         |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_reduces_parts                                         |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_noncontiguous_grad                                    |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_permuted_3d                                           |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_empty                                                 |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_no_shared_storage                                     |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_conjugated_grad                                       |      0 |       1 |       0 |        1 |
| tests/test_complex_backward.py                            | test_complex_backward_rejects_invalid_broadcast                             |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_accuracy_conv_transpose2d_supported                                    |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_accuracy_conv_transpose2d_extended_parameters                          |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_invalid_groups_raise                                  |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_invalid_arguments_raise                               |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_unsupported_dtype_raise                               |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_unbatched_3d_matches_pytorch                          |      0 |       1 |       0 |        1 |
| tests/test_conv_transpose2d.py                            | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                   |      0 |       1 |       0 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm                                                |      0 |       1 |       0 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm_with_alpha                                     |      0 |       1 |       0 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm_transpose                                      |      0 |       1 |       0 |        1 |
| tests/test_deg2rad.py                                     | test_deg2rad_fp8                                                            |      0 |       1 |       0 |        1 |
| tests/test_embedding.py                                   | test_embedding_dense_backward                                               |      0 |       1 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py  | test_fake_quantize_learnable_per_channel_affine_transposed                  |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                  | test_fill_mem_eff_dropout_mask_                                             |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                  | test_fill_mem_eff_dropout_mask__value_range                                 |      0 |       1 |       0 |        1 |
| tests/test_fill_mem_eff_dropout_mask_.py                  | test_fill_mem_eff_dropout_mask__inplace                                     |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor                                              |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_noncontiguous_and_special_values             |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_scalar                                              |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_scalar_tensor                                              |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_out                                          |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_scalar_out                                          |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_scalar_tensor_out                                          |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_tensor_tensor_out_noncontiguous                            |      0 |       1 |       0 |        1 |
| tests/test_float_power.py                                 | test_float_power_out_rejects_non_double_output                              |      0 |       1 |       0 |        1 |
| tests/test_fp8_einsum.py                                  | test_accuracy_fp8_einsum                                                    |      0 |       1 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_reservations_interoperate_with_native_rand               |      0 |       1 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_large_64bit_indexing                                     |      0 |       1 |       0 |        1 |
| tests/test_fused_dropout.py                               | test_fused_dropout_rejects_graph_capture_without_consuming_rng              |      0 |       1 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_complex_rejected                                     |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_complex                                                    |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_trivial_complex                                            |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_complex                                              |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_uplo_upper_complex                                         |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_complex_global                                             |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors_complex_global                       |      0 |       1 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_complex_not_implemented                           |      0 |       1 |       0 |        1 |
| tests/test_logaddexp.py                                   | test_logaddexp_backward_fp64_precision                                      |      0 |       1 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_complex                                                             |      0 |       1 |       0 |        1 |
| tests/test_mH.py                                          | test_mH_0d_warns_and_conjugates                                             |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_rejects_mismatched_k_before_launch                       |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_valid_dimensions_match_reference                         |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_matches_fp64_and_keeps_default_configs                   |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_public_linear_registered_aten_path                                     |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_tuned_linear_capture_and_two_replays                                   |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_parameter_metadata_and_values_preserved                                |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_public_selection_exclusion_branches                                    |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_selection_metadata_rejections                                          |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_tuned_numerical_boundaries                                             |      0 |       1 |       0 |        1 |
| tests/test_metax_linear.py                                | test_tuned_nonfinite_inputs                                                 |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8                                                            |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_repeated_outputs                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_prequantized                                      |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_large_k_scales                                    |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_skinny_epilogue                                   |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_dense_reuse                                       |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_graph_updates                                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_scalar_graph_updates                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_empty                                                      |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_output_dtype                                               |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_independent_and_invalid_out                                |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_broadcast                                         |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_invalid_inputs_and_scales                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_scalar_shapes                                              |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_scaled_mm_interface                               |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_default_dtype                                     |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_invalid_epilogue                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_mthreads_strided_epilogue                                  |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_hopper_external_scales                                     |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_hopper_torch_interface                                     |      0 |       1 |       0 |        1 |
| tests/test_mm_w8a8_fp8.py                                 | test_mm_w8a8_fp8_hopper_torch_rowwise                                       |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_fp8                                                                |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_mthreads_fp8_overflow                                              |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_fp8_                                                               |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_contiguous_alias_expanded                                          |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_complex_complex                                                    |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_complex_float_tensor                                               |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_complex_int_tensor                                                 |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_complex_int_scalar                                                 |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_hopper_broadcast_survives_monkeypatched_next_power_of_2            |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_metax_fp8_broadcast_signed_zero                                    |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_metax_fp8_scalar_signed_zero                                       |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_metax_e5m2_overflow_rounding                                       |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_outer_broadcast_survives_int_only_next_power_of_2                  |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_basic                                                     |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_broadcast                                                 |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_noncontiguous_and_selective                               |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_mixed_dtype                                               |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_complex                                                   |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_registered_dispatch                                       |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_backward_fused_kernel_count                                        |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_small_numel_wide_storage_span                                      |      0 |       1 |       0 |        1 |
| tests/test_mul.py                                         | test_mul_wide_nd_stride_after_narrow_layout                                 |      0 |       1 |       0 |        1 |
| tests/test_padded_dense_to_jagged_forward.py              | test_padded_dense_to_jagged_forward_float64_preserves_bits                  |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_int64_index                                           |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_dynamic_function_with_multiprocess                                     |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_elementwise_tensor_tensor                                      |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_elementwise_tensor_scalar                                      |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_elementwise_broadcast                                          |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_elementwise_mixed_real_complex                                 |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_cross_tensor_tensor                                            |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_cross_tensor_scalar                                            |      0 |       1 |       0 |        1 |
| tests/test_pointwise_dynamic.py                           | test_complex_cross_broadcast                                                |      0 |       1 |       0 |        1 |
| tests/test_repeat.py                                      | test_repeat_backward_single_kernel                                          |      0 |       1 |       0 |        1 |
| tests/test_rsqrt.py                                       | test_rsqrt_backward_single_kernel                                           |      0 |       1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math.py           | test_flaggems_sdpa_math_dispatch_gqa                                        |      0 |       1 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_complex                                                        |      0 |       1 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_large                                                          |      0 |       1 |       0 |        1 |
| tests/test_slogdet.py                                     | test_slogdet_large_1025                                                     |      0 |       1 |       0 |        1 |
| tests/test_sparse_addmm_backward.py                       | test_sparse_addmm_backward_single_kernel_attribution                        |      0 |       1 |       0 |        1 |
| tests/test_sparse_csc_tensor_unsafe.py                    | test_sparse_csc_tensor_unsafe_dtype                                         |      0 |       1 |       0 |        1 |
| tests/test_adaptive_max_pool3d.py                         | test_accuracy_adaptive_max_pool3d_empty_output                              |      0 |       0 |       1 |        1 |
| TOTAL                                                     |                                                                             |    526 |     154 |       1 |      681 |
|                       filepath                       |                            function                            | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | -------------------------------------------------------------- | -----: | ------: | -------: |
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
| tests/test_sum.py                                    | test_sum_dim_out_preserves_strided_buffer                      |      1 |       0 |        1 |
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
| tests/test_tril_backward.py                          | test_tril_backward                                             |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_noncontiguous                               |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_strided_batch_single_launch                 |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_empty                                       |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_rejects_low_rank                            |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_forward_only_override                       |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_wired_into_autograd                         |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_wired_into_autograd_diagonal                |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_keeps_cpu_autograd                          |      1 |       0 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_grid_decomposition                          |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_value_ranges                                  |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_negative_dim                                  |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_non_contiguous                                |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_zero_numel_dim                                |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_one_dim_to_zero_dim                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_zero_dim_raises                               |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_out_of_range_dim_raises                       |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_result_independence                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_dim_meaningful_shape                          |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy                                               |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_low_precision                                 |      1 |       0 |        1 |
| tests/test_unbind_copy.py                            | test_unbind_copy_default_dim                                   |      1 |       0 |        1 |
| tests/test_unique.py                                 | test_unique2                                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate.py     | test_unsafe_masked_index_put_accumulate                        |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward                            |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_dtypes                     |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_precomputed_path           |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_out                        |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa_backward.py         | test_upsample_lanczos2d_aa_backward_noncontiguous_grad         |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d.py                   | test_upsample_trilinear3d                                      |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros                                                     |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_inplace_boundaries_exact                             |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_overwrites_special_values_exact                      |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_noncontiguous_storage_exact                          |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_repeated_calls_exact                                 |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros_factory_poisoned_allocation_exact                   |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_launch_core_dim_limit                                |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_real_large_input_exact                               |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zero_capped_grid_covers_all_tiles_exact                   |      1 |       0 |        1 |
| tests/test_zeros.py                                  | test_zeros_factory_capped_grid_exact                           |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w                    |      0 |       1 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_w.py | test_special_shifted_chebyshev_polynomial_w_n_out_of_range     |      0 |       1 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_float64                            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_keywords_exist_in_this_build                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_degrades_on_compile_error_and_memoizes               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_propagates_a_real_bug                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_strict_mode_raises_instead_of_degrading                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_passes_arguments_through_and_returns_the_fast_result |      0 |       1 |        1 |
| tests/test_tril_backward.py                          | test_tril_backward_non_current_device                          |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy                             |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_dtype_mapping               |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_values                      |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_noncontiguous_batch         |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_transposed                  |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_high_rank_noncontiguous     |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_expanded                    |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_storage_offset              |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_independent_storage         |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_empty                       |      0 |       1 |        1 |
| tests/test_view_as_complex_copy.py                   | test_accuracy_view_as_complex_copy_error_paths                 |      0 |       1 |        1 |
| tests/test_zeros.py                                  | test_zero_launch_grid_capped_at_program_limit                  |      0 |       1 |        1 |
| tests/test_zeros.py                                  | test_zero_capped_grid_covers_all_tiles                         |      0 |       1 |        1 |
| TOTAL                                                |                                                                |    125 |      22 |      147 |
