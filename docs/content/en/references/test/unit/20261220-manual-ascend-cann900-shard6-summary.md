|                                filepath                                |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                                    | test_default_candidate_is_the_current_public_export                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_reference_candidate_does_not_lookup_the_public_export                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_reference_is_explicit_before_any_candidate_lookup            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_omitted_reference_and_nested_mode_restoration                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_real_hooks_ref_mode_full_grid_and_call_report                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_real_hooks_default_and_external_overrides                            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_declaration_fails_only_when_enabled_and_selected             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_missing_or_unused_contract_cannot_pass                               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_fixture_calls_do_not_replace_body                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_fixture_contract_errors_are_failed_in_json                           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_valid_reference_capability_skip_is_not_validation                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_actual_benchmark_methods_require_reference_invocation                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                                    | test_options_are_validated_only_when_enabled                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_stable_state_skips_mode_resolution_and_device_changes_recheck        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_expired_auto_failure_invalidates_dispatch_even_after_idle            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_environment_changes_recheck_and_removal_restores_state               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_changed_mode_clears_compiled_entries                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_failed_resolution_is_not_cached                                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_api_include_state_and_registry_changes_invalidate                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_live_mode_switches_preserve_default_cost_and_expanded                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_invalid_live_setting_raises_until_fixed                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_explicit_default_ignores_irrelevant_model_and_include_changes        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_model_source_is_not_a_mode_selection_dependency                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                            | test_auto_fuse_invalidates_all_entries_for_the_same_model                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_status_uses_stderr_and_flush                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_exception_chain_redacts_url_secrets                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_status_closed_stream_does_not_fail                                   |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation                                                     |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                        | test_addmm_activation_out                                                 |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                                 | test__saturate_weight_to_fp16                                             |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                                 | test__saturate_weight_to_fp16_extreme_values                              |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                                 | test__saturate_weight_to_fp16_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test__saturate_weight_to_fp16.py                                 | test__saturate_weight_to_fp16_nan                                         |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                                           | test_gems_log_prefix                                                      |      1 |      0 |       0 |        1 |
| tests/test_accuracy_utils.py                                           | test_gems_log_logger                                                      |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool3d_backward.py                             | test_adaptive_avg_pool3d_backward_grad_input                              |      1 |      0 |       0 |        1 |
| tests/test_add_relu_.py                                                | test_add_relu__tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                                   | test_addmm_                                                               |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                               | test_alias_copy                                                           |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                               | test_alias_copy_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                               | test_alias_copy_out_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                               | test_alias_copy_out_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_alias_copy.py                                               | test_alias_copy_low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor                                                           |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_bool                                                      |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_dtype_boundaries                                          |      1 |      0 |       0 |        1 |
| tests/test_archsinh.py                                                 | test_arcsinh_                                                             |      1 |      0 |       0 |        1 |
| tests/test_arm_w4a8_g128.py                                            | test_w4a8_g128_packer_rejects_invalid_contracts                           |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh_                                                               |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__range                                                         |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__inplace_identity                                              |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__special_values                                                |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__noncontiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_atanh_.py                                                   | test_atanh__zero_size                                                     |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                                 | test_baddbmm_                                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_with_update_functional.py                        | test_batch_norm_with_update_functional                                    |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits                                     |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_mean                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_sum                                 |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_weight                              |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits.py                         | test_binary_cross_entropy_with_logits_pos_weight                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                                        | test_bitwise_or_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window                                                      |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                                          | test_blackman_window_periodic                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_cpu                                                      |      1 |      0 |       0 |        1 |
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
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_dispatcher_autograd                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_forward_only_override_keeps_autograd                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                           | test_cholesky_solve_backward_invalid_grad_shape                           |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip                                                        |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_                                                       |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__low_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_value_ranges                                           |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_value_ranges_byte                                      |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_scalar_conversion                                      |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_dtype_extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip_nan_propagation                                        |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations                                                         |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_int_bool                                                |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_row_order                                               |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_nan_inf                                                 |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_default_arguments                                       |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_rejects_negative_r                                      |      1 |      0 |       0 |        1 |
| tests/test_combinations.py                                             | test_combinations_rejects_non_1d                                          |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                               | test_accuracy_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d                                                     |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d_bias                                                |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose1d.py                                         | test_conv_transpose1d_groups                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_2d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_2d_dilation                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_1d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_invalid_padding                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_mode.py                                         | test_convolution_mode_same_strided_raises                                 |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_noncontiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                            | test_cosh_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_with_nan                                        |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_posdim_bool                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim                                                 |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_with_nan                                        |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_negdim_bool                                            |      1 |      0 |       0 |        1 |
| tests/test_cummax_helper.py                                            | test_cummax_helper_dim0                                                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad                                                              |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_                                                             |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_byte                                                     |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_value_ranges                                                 |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad__value_ranges                                                |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_params                                                       |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_out_params                                                   |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_byte                                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_int                                                    |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_low_precision                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_single_element                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_value_ranges                                           |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_params                                                 |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                                            | test_diagonal_copy_broadcast                                              |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_coo                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_matches_indices_formula                                |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_unsupported_layouts_raise                              |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                                     | test_accuracy_dimV_dispatch_stability                                     |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout_                                                             |      1 |      0 |       0 |        1 |
| tests/test_dropout_.py                                                 | test_dropout__noop                                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding                                                            |      1 |      0 |       0 |        1 |
| tests/test_embedding.py                                                | test_embedding_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_permuted                                                       |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty                                                                |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                                    | test_empty_default_dtype                                                  |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp                                                                  |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_exp.py                                                      | test_exp_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine_backward.py      | test_fake_quantize_learnable_per_channel_affine_backward_extreme          |      1 |      0 |       0 |        1 |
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
| tests/test_fmax.py                                                     | test_fmax                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_with_nan                                                        |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_range                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_broadcast                                                       |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_nan_injection_grid                                              |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_range                                                       |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_out_strided                                                     |      1 |      0 |       0 |        1 |
| tests/test_fmax.py                                                     | test_fmax_empty_and_zero_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d                                                |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool2d.py                                    | test_fractional_max_pool2d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_functional_sym_constrain_range_for_size.py                  | test_functional_sym_constrain_range_for_size                              |      1 |      0 |       0 |        1 |
| tests/test_fused_moving_avg_obs_fake_quant.py                          | test_accuracy_fused_moving_avg_obs_fake_quant                             |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__tensor                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward_other                                                   |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward_view                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__scalar_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__backward_rejects_leaf                                            |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__scalar_backward_rejects_leaf                                     |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__special_values                                                   |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__aliased_operand                                                  |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__view_receiver                                                    |      1 |      0 |       0 |        1 |
| tests/test_ge_.py                                                      | test_ge__invalid_operand                                                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_accuracy_grid_sampler_2d_backward_grad_input_only                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_accuracy_grid_sampler_2d_backward_grad_grid_only                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward_out_of_range_grid                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward_bicubic_raises                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                                 | test_grid_sampler_2d_backward_reflection_boundaries                       |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar_                                                           |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__byte                                                      |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_range                                               |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__float_scalar_params                                       |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__int_scalar_params                                         |      1 |      0 |       0 |        1 |
| tests/test_gt_scalar_.py                                               | test_gt_scalar__same_value_extremes                                       |      1 |      0 |       0 |        1 |
| tests/test_hardswish_backward.py                                       | test_hardswish_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_hinge_embedding_loss.py                                     | test_hinge_embedding_loss                                                 |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                               | test_huber_loss                                                           |      1 |      0 |       0 |        1 |
| tests/test_huber_loss.py                                               | test_huber_loss_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_igamma_backward.py                                          | test_igamma_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_index_copy.py                                               | test_index_copy_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py                  | test_infinitely_differentiable_gelu_backward                              |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                              | test_is_all_true                                                          |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                              | test_accuracy_is_all_true_empty                                           |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                                 | test_isneginf                                                             |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                                 | test_isneginf_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss                                                              |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_int_reduction                                                |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_functional                                                   |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                                  | test_l1_loss_invalid_reduction                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal                                                           |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_byte                                                      |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_byte                                               |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_float_range                                               |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_int_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_same_value_extremes                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_float_range                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_int_range                                          |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_float_params                                       |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                               | test_less_equal_scalar_int_params                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky_upper                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                          | test_linalg_cholesky_batch                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                               | test_linalg_householder_product                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product.py                               | test_linalg_householder_product_batched                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu.py                                                | test_linalg_lu_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_edge                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_1d_rejected                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_same_dim_rejected                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_unsupported_ord_rejected                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_out                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_slogdet.py                                           | test_linalg_slogdet                                                       |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_2d_with_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_2d_without_bias                                               |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_3d_with_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_1d_with_bias                                                  |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_bias_cancellation                                             |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_nonvector_bias                                                |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_nonvector_bias_graph                                          |      1 |      0 |       0 |        1 |
| tests/test_linear.py                                                   | test_linear_nonvector_bias_cancellation                                   |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward_direct                                                  |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward_special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward_permuted_3d                                             |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_log_backward.py                                             | test_log_backward_reused_graph_unaligned_gradient                         |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                              | test_log_softmax                                                          |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                              | test_accuracy_log_softmax_out                                             |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                              | test_log_softmax_backward_data                                            |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                              | test_log_softmax_backward_data_large_reduction                            |      1 |      0 |       0 |        1 |
| tests/test_log_softmax.py                                              | test_accuracy_log_softmax_backward_out                                    |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor_                                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor_bool_scalar                                              |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor_broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor_noncontiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor__value_ranges                                            |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor__broadcast_1d                                            |      1 |      0 |       0 |        1 |
| tests/test_logical_xor_.py                                             | test_logical_xor__broadcast_multi                                         |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info                                                         |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info_singular                                                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info_singular_positions                                      |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info_info_shape                                              |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_info_ignores_nonfinite_pivots                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent                 |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info_empty_batch_dimensions                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                             | test_lu_with_info_exact_zero_pivot_position                               |      1 |      0 |       0 |        1 |
| tests/test_masked_select.py                                            | test_masked_select                                                        |      1 |      0 |       0 |        1 |
| tests/test_matrix_exp_backward.py                                      | test_matrix_exp_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm                                                                   |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_broadcast_stride_zero                                             |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_out_vllm_tma_column_major_weight                                  |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_self_transpose                                                    |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_out_self_transpose                                                |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_large_shapes                                               |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_transposed_inputs_and_k_tails                              |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_large_shape_entrypoints                                    |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_out_resize                                          |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_capped_routes                                       |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_narrow_real_core_dim                                |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_panel_loops                                         |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_broadcast_materialize                               |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_specialized_launch_cap                              |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_review_out_validation                                      |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_dense_nt_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_mm.py                                                       | test_mm_ascend_nt_over_launch_cap                                         |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                                        | test_mse_loss_backward_scalar_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num                                                           |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_groupnorm_padded_batches                                             |      1 |      0 |       0 |        1 |
| tests/test_native_group_norm_backward.py                               | test_disabled_outputs_launch_no_unused_kernel                             |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py                | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                             | test_nested_view_from_buffer_copy_oversized_tail                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_dtypes                                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cases                                                 |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_argument_errors                                       |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_rejects_bool_arguments                                |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_paths                                          |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_sparse_group_fallback                          |      1 |      0 |       0 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_ascend_bfloat16_special_values                        |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_accuracy_not_equal                                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_accuracy_not_equal_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_spec_float                                                 |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_spec_int                                                   |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_spec_bool                                                  |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_spec_identical                                             |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_scalar_spec_float                                          |      1 |      0 |       0 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_scalar_spec_int                                            |      1 |      0 |       0 |        1 |
| tests/test_or_scalar.py                                                | test_or_scalar                                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_correctness                                             |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_padding_value                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_empty_error                                             |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_high_rank_boundary                                      |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_large_batch_correctness                                 |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_invalid_shape                                           |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_scalar_error                                            |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_noncontiguous_boundary                                  |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_mixed_device_error                                      |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_mixed_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_pad_sequence.py                                             | test_pad_sequence_zero_output                                             |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                          | test_pixel_unshuffle                                                      |      1 |      0 |       0 |        1 |
| tests/test_pixel_unshuffle.py                                          | test_pixel_unshuffle_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_forward                                     |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_no_grad_with_grad_inputs                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_optional_affine                             |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_large_normalized_shape                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_noncontiguous_fallback                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_rejects_mismatched_metadata                 |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_rejects_mismatched_device                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_validates_normalized_shape                  |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward_optional_affine                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward_large_normalized_shape             |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                                 | test_post_layer_norm_residual_backward_residual_only                      |      1 |      0 |       0 |        1 |
| tests/test_randn_like.py                                               | test_randn_like                                                           |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d                                                     |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_list_padding                                        |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_empty_padding                                       |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_3d_input                                            |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_3d_input                                        |      1 |      0 |       0 |        1 |
| tests/test_reflection_pad2d.py                                         | test_reflection_pad2d_out_empty_padding                                   |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                                      | test_remainder_nonfinite_contract                                         |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                                      | test_remainder_integer_controls                                           |      1 |      0 |       0 |        1 |
| tests/test_remainder_nonfinite.py                                      | test_remainder_empty_contract                                             |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy                                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_noncontiguous_input                            |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_broadcast_input                                |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_storage_offset                                 |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_independent_storage                            |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_zero_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_reshape_copy.py                                             | test_accuracy_reshape_copy_size_mismatch                                  |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round                                                                |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_                                                               |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_decimals                                                       |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_half_to_even                                                   |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_round.py                                                    | test_round_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                                   | test_rshift_tensor                                                        |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                                   | test_rshift_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_rshift.py                                                   | test_rshift_output_overloads                                              |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_flash_attention                                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_flash_attention_ascend_dispatch                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_legacy                                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_legacy_backward                         |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_square_qk_even_mn                       |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_nonsquare_qk                            |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_ascend_d256_gradients                   |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py                             | test_scaled_dot_product_attention_ascend_d256_cached_gradients            |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_import_enumerates_all_cases_without_device_calls                     |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_ascend_known_fnuz_conversion_is_unsupported                          |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_unrelated_compiler_errors_are_not_skipped                            |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_metax_known_native_rowwise_rejection                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_other_native_errors_are_not_skipped                                  |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_resource_and_unknown_errors_propagate                                |      1 |      0 |       0 |        1 |
| tests/test_scaled_mm.py                                                | test_unselected_tests_do_not_probe                                        |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy                                                 |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_noncontiguous_input                             |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_strided_input                                   |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_broadcast_input                                 |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_storage_offset                                  |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_independent_storage                             |      1 |      0 |       0 |        1 |
| tests/test_select_copy.py                                              | test_accuracy_select_copy_error_paths                                     |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_vjp                                                                  |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_sign_always_zero                                                     |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_registered_forward_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_pointwise_autograd                                                   |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_prepared_fresh_gradients                                             |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_prepared_saved_tensor_hook_layout                                    |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_sign_gradient_is_independent_and_writable                            |      1 |      0 |       0 |        1 |
| tests/test_sign_backward.py                                            | test_sign_backward_does_not_retain_input_values                           |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_vjp                                                                  |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_registered_forward_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_index_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_fresh_gradients                                             |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_saved_tensor_hook_layout                                    |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_slice_supplied_gradient                                              |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_fused_forward_layout_and_slice_defaults                              |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_empty_forward                                                        |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_metadata_only_backward_saves_no_tensors                              |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_output_inplace_mutation_then_backward                                |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d_backward.py                           | test_slow_conv_transpose3d_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm                                                         |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_broadcast                                               |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_rejects_shape_mismatch                                  |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_dense_mat1_fallback                                     |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_dense_mat1_uses_gems_addmm                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_out_resize                                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_dispatch_reaches_gems_impl                                           |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_sparse_addmm_out_dense_mat1                                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_addmm.py                                             | test_out_overload_dispatch_reaches_gems_impl                              |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py                       | test_sparse_compressed_tensor_with_dims                                   |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py                       | test_sparse_compressed_tensor_with_dims_zero_nnz                          |      1 |      0 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py                       | test_sparse_compressed_tensor_with_dims_fill_matches_validated            |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_single_diagonal                                              |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_multiple_diagonals                                           |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_various_offsets                                              |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_non_square                                                   |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_empty                                                        |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_layouts                                                      |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_1d_scalar_promotion                                          |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_offsets_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_spdiags.py                                                  | test_spdiags_duplicate_offsets                                            |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                           | test_special_chebyshev_polynomial_w                                       |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                           | test_special_chebyshev_polynomial_w_out_of_domain                         |      1 |      0 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py                           | test_special_chebyshev_polynomial_w_out                                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                          | test_model_loaded_once_per_version                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                          | test_proposer_cache_separates_outer_package_versions                      |      0 |      0 |       1 |        1 |
| tests/test_and_tensor.py                                               | test_and_tensor_non_contiguous                                            |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                            | test_w4a8_g128_matches_reference                                          |      0 |      0 |       1 |        1 |
| tests/test_arm_w4a8_g128.py                                            | test_w4a8_g128_decode_is_repeatable                                       |      0 |      0 |       1 |        1 |
| tests/test_batch_norm_with_update_functional.py                        | test_batch_norm_with_update_functional_no_running_stats                   |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double                                                          |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_strided                                                  |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_special_values                                           |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_integer_limits                                           |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_autograd                                                 |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_complex                                                  |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_negative_view                                            |      0 |      0 |       1 |        1 |
| tests/test_cast_Double.py                                              | test_cast_Double_sparse                                                   |      0 |      0 |       1 |        1 |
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
| tests/test_clip.py                                                     | test_accuracy_clip_fp8                                                    |      0 |      0 |       1 |        1 |
| tests/test_clip.py                                                     | test_accuracy_clip__fp8                                                   |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm                                              |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_with_alpha                                   |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                                           | test_accuracy_cslt_sparse_mm_transpose                                    |      0 |      0 |       1 |        1 |
| tests/test_deg2rad.py                                                  | test_deg2rad_fp8                                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding.py                                                | test_embedding_dense_backward                                             |      0 |      0 |       1 |        1 |
| tests/test_ge_.py                                                      | test_ge__unsupported_dtype                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_2d                                                                   |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_2d_keepdim                                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_batch                                                                |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_batch_nondefault_dim                                                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_dtype_param                                                          |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                                       | test_large                                                                |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                             | test_index_put_large_paged_stride_and_graph                               |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                             | test_index_put_transposed_and_accumulate                                  |      0 |      0 |       1 |        1 |
| tests/test_mm.py                                                       | test_mm_kernel_general_host_tma_vllm_column_major_weight_compile_error    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_special_values                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_storage_offset                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_fallback                                            |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_scalar_delegates                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                               | test_nan_to_num_hygon_metadata_delegates                                  |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                               | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                               | test_hw1_fixed_seed_fp64_derivative                                       |      0 |      0 |       1 |        1 |
| tests/test_native_group_norm_backward.py                               | test_hw1_nearly_constant_groups                                           |      0 |      0 |       1 |        1 |
| tests/test_nll_loss2d_backward.py                                      | test_nondefault_stream                                                    |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cuda_complex                                          |      0 |      0 |       1 |        1 |
| tests/test_nonzero_static.py                                           | test_nonzero_static_cuda_paths                                            |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_spec_fp8                                                   |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8_weight_updates                                    |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8_encodings                                         |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8                                                   |      0 |      0 |       1 |        1 |
| tests/test_rms_norm_w8a16_fp8.py                                       | test_rms_norm_w8a16_fp8_mthreads_shapes                                   |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_fp8                                                            |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round__fp8                                                           |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_out_fp8                                                        |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_decimals_half_scaled_tie                                       |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_backward_single_kernel                                         |      0 |      0 |       1 |        1 |
| tests/test_round.py                                                    | test_round_decimals_aten_overload                                         |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm                                                            |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_out                                                        |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_empty                                                      |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_schema                                                     |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_fast_route                                                 |      0 |      0 |       1 |        1 |
| tests/test_scaled_mm.py                                                | test_scaled_mm_descriptor_dtype_switch                                    |      0 |      0 |       1 |        1 |
| tests/test_sign_backward.py                                            | test_backward_input_device_guard                                          |      0 |      0 |       1 |        1 |
| tests/test_sign_backward.py                                            | test_prepared_current_stream_and_hooks                                    |      0 |      0 |       1 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_prepared_current_stream_and_hooks                                    |      0 |      0 |       1 |        1 |
| tests/test_slice_scatter_backward.py                                   | test_same_device_backend_requirement                                      |      0 |      0 |       1 |        1 |
| tests/test_not_equal.py                                                | test_not_equal_spec_broadcast                                             |      0 |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_low_precision                                                  |      0 |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round__low_precision                                                 |      0 |      1 |       0 |        1 |
| tests/test_round.py                                                    | test_round_out_low_precision                                              |      0 |      1 |       0 |        1 |
| TOTAL                                                                  |                                                                           |    484 |      4 |      76 |      564 |
|                     filepath                     |                            function                            | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_special_i0.py                         | test_special_i0                                                |      1 |       0 |        1 |
| tests/test_special_i0.py                         | test_special_i0_out                                            |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                | test_special_log_softmax                                       |      1 |       0 |        1 |
| tests/test_special_log_softmax.py                | test_special_log_softmax_large_n                               |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py  | test_special_scaled_modified_bessel_k1                         |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py  | test_special_scaled_modified_bessel_k1_out                     |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py  | test_special_scaled_modified_bessel_k1_edge_cases              |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_broadcast                                    |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out                                          |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_tensor_scalar                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_tensor_scalar_out                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_scalar_tensor                                |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_scalar_tensor_out                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_special_values                               |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_numerical_regimes                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_negative_noninteger_q                        |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_integer_promotion                            |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_half_bfloat16_promotion                      |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_rejects_native_low_precision                 |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out_exact_alias                              |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out_partial_overlap_rejected                 |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_out_casts_after_float_compute                |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_q_gradient                                   |      1 |       0 |        1 |
| tests/test_special_zeta.py                       | test_special_zeta_x_gradient_is_not_implemented                |      1 |       0 |        1 |
| tests/test_sspaddmm.py                           | test_sspaddmm                                                  |      1 |       0 |        1 |
| tests/test_sspaddmm.py                           | test_sspaddmm_out                                              |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_tensor                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_scalar                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_tensor_                                        |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_tensor_scalar_                                        |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_scalar_tensor                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_scalar_scalar                                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_rejects_integer_alpha_before_writes          |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_uses_result_dtype_for_alpha                  |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_allows_only_cpu_scalars_across_devices       |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_contract_rejects_bool_subtraction                     |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_range_before_writes                    |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_range_boundary                         |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_uses_promoted_dtype_for_inplace        |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_integral_alpha_scalar_abi_before_dispatch             |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_inplace_cpu_scalar_destination_stays_on_cpu           |      1 |       0 |        1 |
| tests/test_t_copy.py                             | test_accuracy_t_copy                                           |      1 |       0 |        1 |
| tests/test_t_copy.py                             | test_accuracy_t_copy_out                                       |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_required_tle_covers_every_primitive_the_ops_call          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_reports_only_absent_names                |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_accepts_var_keyword                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_unreadable_signature_defers              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_missing_keywords_unwraps_triton_builtins                  |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_probe_honours_the_environment_opt_out                     |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_env_disabled_spellings                                    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_env_not_disabled_by_other_values                          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_probe_reports_a_reason_when_unavailable                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_probe_handles_runtime_error_from_tle_getattr              |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_compile_error_is_recognised_by_module_and_name            |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_unrelated_errors_are_not_compile_errors                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_compile_error_recognised_through_a_subclass               |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_raised_inside_triton_distinguishes_the_deepest_frame      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_raised_inside_triton_ignores_unrelated_exception_types    |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_helpers_agree_with_each_other                        |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_rows_is_a_power_of_two_within_bounds                 |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_rows_never_returns_zero_for_an_overwide_row          |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_tile_rows_shrinks_as_live_tiles_grow                      |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_next_pow2_matches_triton_above_zero                       |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_next_pow2_documented_difference_at_zero                   |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_has_no_duplicates                                         |      1 |       0 |        1 |
| tests/test_tensorview_ascend.py                  | test_has_no_duplicates_on_an_empty_index                       |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                 | test_to_sparse_backward_sparse_grad                            |      1 |       0 |        1 |
| tests/test_to_sparse_backward.py                 | test_to_sparse_backward_dense_grad                             |      1 |       0 |        1 |
| tests/test_trilinear.py                          | test_trilinear_basic                                           |      1 |       0 |        1 |
| tests/test_trilinear.py                          | test_trilinear_with_reduction                                  |      1 |       0 |        1 |
| tests/test_trilinear.py                          | test_trilinear_broadcast                                       |      1 |       0 |        1 |
| tests/test_trilinear.py                          | test_trilinear_large_reduction                                 |      1 |       0 |        1 |
| tests/test_trilinear.py                          | test_trilinear_out                                             |      1 |       0 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_regressions                            |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py       | test_accuracy_underscore_sobol_engine_draw                     |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py       | test_accuracy_underscore_sobol_engine_draw_with_offset         |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py       | test_accuracy_underscore_sobol_engine_draw_edge_cases          |      1 |       0 |        1 |
| tests/test_underscore_sobol_engine_draw.py       | test_accuracy_underscore_sobol_engine_draw_large               |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_int                                            |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_float                                          |      1 |       0 |        1 |
| tests/test_unique_dim.py                         | test_unique_dim_returns_three_tensors                          |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py              | test_upsample_bicubic2d_aa                                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py              | test_upsample_bicubic2d_aa_backward                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                 | test_upsample_nearest1d                                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_max_dim                |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_min_dim                |      1 |       0 |        1 |
| tests/test_view_copy.py                          | test_view_copy                                                 |      1 |       0 |        1 |
| tests/test_sub.py                                | test_sub_complex_complex                                       |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_float_tensor                                  |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_int_tensor                                    |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_int_scalar                                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_required_tle_keywords_exist_in_this_build                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_call_degrades_on_compile_error_and_memoizes               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_call_propagates_a_real_bug                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_strict_mode_raises_instead_of_degrading                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                  | test_call_passes_arguments_through_and_returns_the_fast_result |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_basic                                  |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_reduction                              |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_expand_broadcast                       |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_expand_rounding                        |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_noncontiguous_and_selective            |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_registered_dispatch                    |      0 |       1 |        1 |
| tests/test_trilinear.py                          | test_trilinear_backward_fused_kernel_count                     |      0 |       1 |        1 |
| TOTAL                                            |                                                                |     88 |      16 |      104 |
