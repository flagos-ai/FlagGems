|                           filepath                            |                                  function                                   | passed | failed | skipped | SUBTOTAL |
| ------------------------------------------------------------- | --------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                           | test_default_candidate_is_the_current_public_export                         |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_reference_candidate_does_not_lookup_the_public_export                  |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_missing_reference_is_explicit_before_any_candidate_lookup              |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_omitted_reference_and_nested_mode_restoration                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_real_hooks_ref_mode_full_grid_and_call_report                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_real_hooks_default_and_external_overrides                              |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_missing_declaration_fails_only_when_enabled_and_selected               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_missing_or_unused_contract_cannot_pass                                 |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_fixture_calls_do_not_replace_body                                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_fixture_contract_errors_are_failed_in_json                             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_valid_reference_capability_skip_is_not_validation                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_actual_benchmark_methods_require_reference_invocation                  |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                           | test_options_are_validated_only_when_enabled                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_stable_state_skips_mode_resolution_and_device_changes_recheck          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_expired_auto_failure_invalidates_dispatch_even_after_idle              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_environment_changes_recheck_and_removal_restores_state                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_changed_mode_clears_compiled_entries                                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_failed_resolution_is_not_cached                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_api_include_state_and_registry_changes_invalidate                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_live_mode_switches_preserve_default_cost_and_expanded                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_invalid_live_setting_raises_until_fixed                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_explicit_default_ignores_irrelevant_model_and_include_changes          |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_model_source_is_not_a_mode_selection_dependency                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                   | test_auto_fuse_invalidates_all_entries_for_the_same_model                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_status_uses_stderr_and_flush                                           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_exception_chain_redacts_url_secrets                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_status_closed_stream_does_not_fail                                     |      1 |      0 |       0 |        1 |
| tests/test_Concat.py                                          | test_Concat                                                                 |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                     | test__pin_memory                                                            |      1 |      0 |       0 |        1 |
| tests/test__pin_memory.py                                     | test__pin_memory_registered_on_cpu_key                                      |      1 |      0 |       0 |        1 |
| tests/test__weight_norm.py                                    | test_underscore_weight_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_avg_pool1d.py                             | test_accuracy_adaptive_avg_pool1d_forward                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool3d_backward.py                    | test_adaptive_max_pool3d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_addcdiv_.py                                        | test_addcdiv_                                                               |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_real_dtypes                                                    |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_0d                                                             |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_1d_matches_native_error                                        |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_mutation_through_view                                          |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_matches_native_view_table                                      |      1 |      0 |       0 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_diagnostics_parity                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax                                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_accuracy_aminmax_no_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test__aminmax                                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test__aminmax_zero                                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test__aminmax_inf                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test__aminmax_int                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test__aminmax_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test__aminmax_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_underscore_aminmax_nan                                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_underscore_aminmax_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_underscore_aminmax_out_resizes_and_aliases                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_underscore_aminmax_out_rejects_mismatch                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_underscore_aminmax_empty_matches_aten                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_coordinate_view                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_no_dim_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_strided_nan                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_empty_axis                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_wide_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_strided_out                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_sampled_rows                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_out_alias                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_out_contract                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_negative_output                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_validate_both_outputs_before_write                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_inference_output_guard                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_shared_output_version                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_private_output_version                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_grid_stride                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_column_tail                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_overlapping_tail                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_odd_row_pairs                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_same_out                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_ascend_legacy_double_nan                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_ties                                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_zero_ties_in_tail                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_selective_gradient                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_negative_views                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_rounded_ties                                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_noncontiguous_and_nan                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                         | test_aminmax_backward_single_kernel                                         |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos                                                                 |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_                                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_byte_promote                                                    |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos__integer_rejects                                                |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_range                                                           |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_int_promote                                                     |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_broadcast                                                       |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_noncontig                                                       |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_special_values                                                  |      1 |      0 |       0 |        1 |
| tests/test_arccos.py                                          | test_arccos_zero_size                                                       |      1 |      0 |       0 |        1 |
| tests/test_argmin.py                                          | test_argmin                                                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_asinh                                                                  |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_asinh_various_sizes                                                    |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_asinh_edge_cases                                                       |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_asinh_empty_tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_accuracy_asinh_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_asinh_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_asinh.py                                           | test_asinh__empty_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_complex                                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_zero_dim                                           |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_one_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_two_dim_identity                                   |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_high_rank_identity                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_non_contiguous                                     |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_alias_semantics                                    |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_dtype_neutrality                                   |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_zero_sized                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                      | test_accuracy_atleast_2d_dispatch_stability                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_backward_elemt.py                       | test_batch_norm_backward_elemt                                              |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_                                                             |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_various_p                                                    |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli                                                              |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_dynamic                                               |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_strides_and_generator                                 |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_inplace_view                                          |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_large_stream                                          |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_negative_views                                        |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_reject_before_write                                   |      1 |      0 |       0 |        1 |
| tests/test_bernoulli.py                                       | test_bernoulli_ascend_zero_gradient                                         |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                        | test_binomial                                                               |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                        | test_binomial_large_count                                                   |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                        | test_binomial_varying_prob                                                  |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                        | test_binomial_edge_probs                                                    |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                        | test_binomial_zero_count                                                    |      1 |      0 |       0 |        1 |
| tests/test_binomial.py                                        | test_binomial_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar_tensor.py                        | test_bitwise_or_scalar_tensor                                               |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                             | test_block_diag_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                             | test_backward_real_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                             | test_block_diag_backward_views_higher_order                                 |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                             | test_block_diag_backward_views_one_input                                    |      1 |      0 |       0 |        1 |
| tests/test_block_diag_backward.py                             | test_general_backward_first_order_only_contract                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float                                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_strided                                                     |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_integer_limits                                              |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_autograd                                                    |      1 |      0 |       0 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_cpu                                                         |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                   | test_cdist_forward                                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve                                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_larger_shapes                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_rhs_boundaries                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_upper                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_transpose_contiguous_factor                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_blocked_single_rhs                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_ascend_batched_small_lower_single_rhs                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_ascend_blocked_single_rhs_conditioned                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_fp32_blocked_upper                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_fp32_blocked_lower                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_batch                                                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_broadcast_batch                                         |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_noncontiguous_inputs                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_scaled_inputs                                           |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_conditioned_matrix                                      |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_accuracy                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_direct                                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_out_resizes_for_broadcast_result                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_out_noncontiguous_and_alias                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_out_rejects_incompatible_dtype                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_out_rejects_different_device                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_empty_input                                             |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_invalid_inputs                                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_backward_empty_rhs_zeroes_factor_grad                   |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_function_factor_grad_shares_batch                       |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_backward_alternating_broadcast                          |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_dispatcher_autograd                                     |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_forward_only_override_keeps_autograd                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_backward_invalid_grad_shape                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                    | test_clamp_tensor                                                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_tensor.py                                    | test_clamp_tensor_                                                          |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                    | test_column_stack                                                           |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                    | test_column_stack_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                    | test_exception_column_stack                                                 |      1 |      0 |       0 |        1 |
| tests/test_column_stack.py                                    | test_column_stack_rejects_mismatched_rank                                   |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                        | test_constant_pad_nd_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                        | test_constant_pad_nd_backward_reference_grad_values                         |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                        | test_conv_tbc                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                        | test_conv_tbc_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_layout                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_empty_batch                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_empty_channel                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_invalid                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_deterministic                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_out                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_large_reduction                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_out_strided                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_out_input_alias                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_invalid_tensors                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_spatial_boundaries                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_channel_tiles                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_large_dilation                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_fresh_buffers                                     |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                       | test_copysign_                                                              |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                 | test_cross_attention_matches_reference                                      |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                 | test_cross_attention_mask_contract                                          |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                 | test_fully_masked_rows_are_exact_zero                                       |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                 | test_noncontiguous_qkv_and_mask                                             |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                 | test_cross_attention_validation_contract                                    |      1 |      0 |       0 |        1 |
| tests/test_cross_attention.py                                 | test_head_dimension_upper_bound                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                      | test_cudnn_convolution_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                      | test_cudnn_convolution_backward_shape_and_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                          | test_cumsum                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                          | test_cumsum_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                          | test_cumsum_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                          | test_cumsum_out_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_keeps_declared_name_when_backend_is_available                          |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_uses_registered_privateuse1_name                                       |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_env_override_wins                                                      |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_falls_back_to_declared_name_without_privateuse1                        |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_torch_fl_ascend_binds_registered_runtime                               |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_native_ascend_uses_npu_before_torch_fl_registration                    |      1 |      0 |       0 |        1 |
| tests/test_device_name_resolution.py                          | test_explicit_vendor_keeps_existing_runtime_selection                       |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                | test_digamma_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                | test_digamma_backward_functional                                            |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                | test_digamma_backward_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                | test_digamma_backward_negative_input                                        |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                | test_digamma_backward_igamma_precision                                      |      1 |      0 |       0 |        1 |
| tests/test_digamma_backward.py                                | test_digamma_backward_use_gems_entry                                        |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide                                                                 |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_low_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_value_ranges                                                    |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_low_precision_value_ranges                                      |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_broadcast                                                       |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_sentinel_divisors                                               |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_scalar_params                                                   |      1 |      0 |       0 |        1 |
| tests/test_divide.py                                          | test_divide_scalar_params_low_precision                                     |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                           | test_dyn_quant_matmul_4bit_channelwise                                      |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                           | test_dyn_quant_matmul_4bit_groupwise                                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                           | test_dyn_quant_matmul_4bit_noncontiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                           | test_dyn_quant_matmul_4bit_rounding_and_nibbles                             |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                           | test_dyn_quant_matmul_4bit_invalid                                          |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                           | test_dyn_quant_matmul_4bit_compile                                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_renorm_.py                               | test_embedding_renorm_                                                      |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq_                                                                    |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq_scalar_                                                             |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq__range                                                              |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq__self_compare                                                       |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq__broadcast                                                          |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq_scalar__range                                                       |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq_scalar__wrapped_number                                              |      1 |      0 |       0 |        1 |
| tests/test_eq_.py                                             | test_eq_scalar__special_scalars                                             |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                           | test_expm1                                                                  |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                           | test_expm1_backward                                                         |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                           | test_expm1_backward_expanded_grad                                           |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                           | test_expm1_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_expm1.py                                           | test_expm1_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py      | test_accuracy_fake_quantize_per_channel_affine_cachemask                    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py      | test_accuracy_fake_quantize_per_channel_affine_cachemask_half_to_even       |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py      | test_accuracy_fake_quantize_per_channel_affine_cachemask_noncontiguous      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask.py      | test_accuracy_fake_quantize_per_channel_affine_cachemask_empty              |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout                                                        |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_no_train                                               |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_p_zero                                                 |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_p_one                                                  |      1 |      0 |       0 |        1 |
| tests/test_feature_dropout.py                                 | test_feature_dropout_inplace                                                |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                          | test_flash_attn_varlen_func                                                 |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                          | test_flash_attn_varlen_func_noncontiguous_kv_cache                          |      1 |      0 |       0 |        1 |
| tests/test_flash_attn_varlen_func.py                          | test_flash_attn_varlen_func_swap_qg                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_abs_inplace_fast_path                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_abs_inplace_fallback_cases                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_abs_inplace_int_fallback                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_abs_inplace_writes_through_view                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_abs_inplace_registration_is_live                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_abs_inplace_rejects_empty_list                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_fast_path                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_half_to_even                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_large_magnitude                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_fallback_cases                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_writes_through_view                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_registration_is_live                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_round_inplace_rejects_empty_list                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_sign_inplace_fast_path                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_sign_inplace_fallback_cases                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_sign_inplace_int_fallback                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_sign_inplace_writes_through_view                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_sign_inplace_registration_is_live                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                          | test_foreach_sign_inplace_rejects_empty_list                                |      1 |      0 |       0 |        1 |
| tests/test_fractional_max_pool3d_backward.py                  | test_accuracy_fractional_max_pool3d_backward                                |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_amsgrad_history                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_grad_scale                                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_adam.py                                      | test_fused_adam_preserves_inputs_with_grad_scale                            |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_no_weight                                               |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_aten_dispatch                                           |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward_multidim                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_multidim_autograd                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_rms_norm.py                                  | test_fused_rms_norm_backward_no_weight                                      |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu                                                                    |      1 |      0 |       0 |        1 |
| tests/test_glu.py                                             | test_glu_backward                                                           |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_native_group_norm                                                      |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_group_norm                                                             |      1 |      0 |       0 |        1 |
| tests/test_group_norm.py                                      | test_group_norm_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window                                                         |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic                                                |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha                                          |      1 |      0 |       0 |        1 |
| tests/test_hamming_window.py                                  | test_hamming_window_periodic_alpha_beta                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh_                                                              |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__explicit                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_histc_backward.py                                  | test_histc_nondifferentiable                                                |      1 |      0 |       0 |        1 |
| tests/test_igamma_backward.py                                 | test_igamma_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_index_copy.py                                      | test_index_copy_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward                                |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_int16                          |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_broadcast                      |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py         | test_infinitely_differentiable_gelu_backward_large_grad                     |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_is_all_true                                                            |      1 |      0 |       0 |        1 |
| tests/test_is_all_true.py                                     | test_accuracy_is_all_true_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                        | test_isneginf                                                               |      1 |      0 |       0 |        1 |
| tests/test_isneginf.py                                        | test_isneginf_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss                                                                |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_int_reduction                                                  |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_functional                                                     |      1 |      0 |       0 |        1 |
| tests/test_l1_loss.py                                         | test_l1_loss_invalid_reduction                                              |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal                                                             |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_byte                                                        |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_byte                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_float_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_int_range                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_same_value_extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_float_range                                          |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_int_range                                            |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_float_params                                         |      1 |      0 |       0 |        1 |
| tests/test_less_equal.py                                      | test_less_equal_scalar_int_params                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky_upper                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_cholesky.py                                 | test_linalg_cholesky_batch                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_batched                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_partial_grads                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_fewer_reflectors                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_single_reflector                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_householder_product_backward.py             | test_linalg_householder_product_backward_empty                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_matches_native                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_backward.py                              | test_linalg_lu_backward_forward_unchanged                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_common                                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_large                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_out_parameter                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_linalg_matrix_power_out                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_out_missing_raises                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_power.py                             | test_invalid_shape_rejected                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_lower_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_upper_left                                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_right                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_unitriangular                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_batched_multiblock                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_grid_above_core_count                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_linalg_solve_triangular_out                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_empty                                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_large_n_f64                                                            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                        | test_linspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                     | test_log_normal_                                                            |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                     | test_log_normal__empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_positive_definite                                               |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_batch                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_negative_and_singular                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_tiny_nonzero_pivots                                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_noncontiguous_and_exported_api                                  |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_ascend_pivot_signs                                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_rejects_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                          | test_logdet_errors                                                          |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                        | test_logspace                                                               |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_int                                                     |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_2d                                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_3d                                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_rank_cases                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_noncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_large_k                                                         |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_mismatched_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_incompatible_shapes                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_scalar_operand                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_integral_input                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_registered_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_grad                                                            |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out                                                             |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_resizes_buffer                                              |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_rank_cases                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_matmul.py                                          | test_matmul_out_wrong_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                      | test_max_pool1d                                                             |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                      | test_max_pool1d_default_stride                                              |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                               | test_mse_loss_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_mse_loss_backward.py                               | test_mse_loss_backward_scalar_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num                                                             |      1 |      0 |       0 |        1 |
| tests/test_native_channel_shuffle.py                          | test_native_channel_shuffle                                                 |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_negative_contiguous_gradients_with_storage_offsets                     |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_forward_and_backward_match_native_zero_sign_and_nan_bits               |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_backward_has_gradient_with_respect_to_incoming_gradient                |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_fake_tensor_never_reads_storage                                    |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_functionalization_preserves_inplace_update                         |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_direct_meta_metadata_and_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_keeps_higher_order_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_neg_backward.py                                    | test_neg_without_block_pointer_api                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_nested_tensor_from_tensor_list                                         |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                  | test_dispatch_reaches_gems_impl                                             |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta                                       |      1 |      0 |       0 |        1 |
| tests/test_new_zeros_with_same_feature_meta.py                | test_new_zeros_with_same_feature_meta_invalid_batch_dims                    |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_plain                                                          |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_coo_hybrid                                                         |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_matches_values_formula                                             |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_single_entry                                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_uncoalesced                                                        |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_zero_values_still_count                                            |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_layouts                                                 |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_compressed_zero_nnz                                                |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dense_raises                                                       |      1 |      0 |       0 |        1 |
| tests/test_nnz.py                                             | test_nnz_dispatch_stability                                                 |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_backward                                                               |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_dispatch_and_compute                                                   |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_saved_hooks_and_fresh_data                                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradient_ownership                                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_tensor_parameter_dtype_and_zero_derivative                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_mixed_tensor_parameter_output_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_derivatives_are_fresh_and_outputs_do_not_alias                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_have_dense_writable_storage                             |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_inference_does_not_prepare_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_zero_gradients_on_active_backend_stream                                |      1 |      0 |       0 |        1 |
| tests/test_normal_backward.py                                 | test_normal_input_mutation                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T                                                                |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_shares_storage                                                 |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_low_rank_distinct_object                                       |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_noncontiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_strided_and_expanded                                           |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_autograd                                                       |      1 |      0 |       0 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_rejects_non_tensor                                             |      1 |      0 |       0 |        1 |
| tests/test_outer.py                                           | test_outer                                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_registers_operators_to_torch_ops_namespace                             |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_idempotent_multiple_calls                                              |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_callable                                                  |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_with_clamp_callable                                       |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_rms_norm_callable                                                      |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_dtypes                                                    |      1 |      0 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                                | test_silu_and_mul_shapes                                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_with_non_tensor_input                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num1                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_input_num3                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_missing_output_dtype_promotion_rules                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_mismatch_output_num                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_missing_input_info                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_tensor_inputs1                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_tensor_inputs2                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_outputs1                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_no_outputs2                                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_illegal_dtypes                                         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_function_schema_multiple_outputs                                       |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_without_non_tensor_args                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_non_tensor_args                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiple_outputs                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting                                     |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_broadcasting2                                    |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_predefined_out                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out1                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_some_predefined_out2                             |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_bool_input_and_output                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation                                  |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer                                        |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_out_permute                            |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_broadcast                              |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_nd_buffer_expand                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_different_stride_order                           |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_mixing_strided_buffer_and_tensor |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting1   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_support_broadcasting2   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_manual_instantiation_does_not_allocate_output         |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_gsl                                                   |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_0d_task                                               |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_unary                                 |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_zero_sized_task_binary                                |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multithread                                      |      1 |      0 |       0 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_real_inputs_bypass                                             |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_no_grad_with_grad_inputs                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_optional_affine                               |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_large_normalized_shape                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_noncontiguous_fallback                        |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_metadata                   |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_rejects_mismatched_device                     |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_validates_normalized_shape                    |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward                                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_optional_affine                      |      1 |      0 |       0 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_residual_only                        |      1 |      0 |       0 |        1 |
| tests/test_randint_like.py                                    | test_randint_like                                                           |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_uses_flag_gems_view_path                                          |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_complex_view_semantics                                            |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_noncontiguous_complex_view                                        |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_non_complex_returns_input                                         |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_float8_returns_input                                              |      1 |      0 |       0 |        1 |
| tests/test_real.py                                            | test_real_conjugate_view_version_tracking                                   |      1 |      0 |       0 |        1 |
| tests/test_reglu.py                                           | test_reglu                                                                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_output_dtype_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_replication_pad1d_backward.py                      | test_replication_pad1d_backward_grad_input_takes_input_options              |      1 |      0 |       0 |        1 |
| tests/test_resize_output.py                                   | test_resize_output                                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_forward_modes                                                 |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_comprehensive_forward_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_large_hidden                                                  |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_dropout_one                                                   |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data                                                          |      1 |      0 |       0 |        1 |
| tests/test_rnn_tanh.py                                        | test_rnn_tanh_data_dispatch                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__custom_bounds                                                   |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__inplace                                                         |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__training                                                        |      1 |      0 |       0 |        1 |
| tests/test_rrelu_.py                                          | test_rrelu__non_contiguous                                                  |      1 |      0 |       0 |        1 |
| tests/test_rwkv_ka_fusion.py                                  | test_accuracy_rwkv_kafusion                                                 |      1 |      0 |       0 |        1 |
| tests/test_scaled_dot_product_fused_attention_overrideable.py | test_scaled_dot_product_fused_attention_overrideable                        |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_vjp                                                                    |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_registered_forward_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_index_autograd                                                         |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_fresh_gradients                                               |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_saved_tensor_hook_layout                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_vjp                                                     |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_native_unsupported_gradient_shape                       |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scalar_scatter_invalid_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_supplied_gradient                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_scatter_repeated_destinations_vjp                                      |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_indices                                                |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_transposed_scatter_layout                                              |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_frozen_larger_source                                                   |      1 |      0 |       0 |        1 |
| tests/test_scatter_backward.py                                | test_invalid_scatter_shape                                                  |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter                                                         |      1 |      0 |       0 |        1 |
| tests/test_select_scatter.py                                  | test_select_scatter_with_self_overlapping_input                             |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                         | test_signbit                                                                |      1 |      0 |       0 |        1 |
| tests/test_signbit.py                                         | test_signbit_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter.py                                   | test_slice_scatter                                                          |      1 |      0 |       0 |        1 |
| tests/test_slice_scatter.py                                   | testslice_scatter_with_self_overlapping_input                               |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d                                                  |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_bias                                             |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_strided_bias                                     |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_output_padding_dilation                          |      1 |      0 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                           | test_slow_conv_transpose3d_scalar_stride                                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                 | test_model_loaded_once_per_version                                          |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                 | test_proposer_cache_separates_outer_package_versions                        |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_complex_dtypes                                                 |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_conjugate_bit_input                                            |      0 |      0 |       1 |        1 |
| tests/test_adjoint.py                                         | test_adjoint_dispatch_stability                                             |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                          | test_arccos_range_fp8                                                       |      0 |      0 |       1 |        1 |
| tests/test_arccos.py                                          | test_arccos_special_values_fp8                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_tail_masks                                                      |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_nan_across_tiles                                                |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_noncontiguous                                                   |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_scalar_empty_outer                                              |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_invalid                                                         |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_int64_nonlast                                                   |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_flat_nan_precedes_neg_inf                                       |      0 |      0 |       1 |        1 |
| tests/test_argmin.py                                          | test_argmin_fp16_nonlast_dimension                                          |      0 |      0 |       1 |        1 |
| tests/test_block_diag_backward.py                             | test_backward_uses_gems_compute                                             |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_complex                                                     |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_negative_view                                               |      0 |      0 |       1 |        1 |
| tests/test_cast_Float.py                                      | test_cast_Float_sparse                                                      |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_small_gather_single_rhs                                 |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_fp64_blocked                                            |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_noncontiguous                                   |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_broadcast                                       |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_small_gather_conditioned                        |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_blocked                                         |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_blocked_conditioned                             |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_lazy_conjugate_upper                            |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_lazy_conjugate_with_all_gems                    |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_out_safe_dtype_cast                                     |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_function_autograd                                       |      0 |      0 |       1 |        1 |
| tests/test_cholesky_solve.py                                  | test_cholesky_solve_complex_backward_rejected                               |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_fp64_precision                                    |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_64bit_address                                     |      0 |      0 |       1 |        1 |
| tests/test_convolution_backward.py                            | test_convolution_backward_repeated_input_alias                              |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                          | test_cumsum_scalar                                                          |      0 |      0 |       1 |        1 |
| tests/test_cumsum.py                                          | test_cumsum_scalar_invalid_dim                                              |      0 |      0 |       1 |        1 |
| tests/test_hardtanh_.py                                       | test_hardtanh__unsupported_dtype                                            |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                             | test_hygon_native_dropout_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_hygon_flash_dropout.py                             | test_hygon_dropout_capability_guards                                        |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_residual_f64                                                           |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                         | test_no_tle_fallback                                                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_dtype_and_endpoints                           |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_cpu_allocation_options                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_default_and_meta_device                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                        |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_existing_step_rejection                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output               |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_endpoints                                |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation                 |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_allocation_options                       |      0 |      0 |       1 |        1 |
| tests/test_linspace.py                                        | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                   |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4                                            |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_nonfinite                                  |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_stable_lu                                  |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_fp64_large_batch_4x4_pathological                               |      0 |      0 |       1 |        1 |
| tests/test_logdet.py                                          | test_logdet_rejects_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_make_dual_copy.py                                  | test_make_dual_copy_complex                                                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_rejects_mismatched_k_before_launch                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_valid_dimensions_match_reference                         |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_matches_fp64_and_keeps_default_configs                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_linear_registered_aten_path                                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_linear_capture_and_two_replays                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_parameter_metadata_and_values_preserved                                |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_public_selection_exclusion_branches                                    |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_selection_metadata_rejections                                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_numerical_boundaries                                             |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                    | test_tuned_nonfinite_inputs                                                 |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                         | test_mm_w8a8_mthreads_long_k_tail                                           |      0 |      0 |       1 |        1 |
| tests/test_mm_w8a8.py                                         | test_mm_w8a8_mthreads_long_k_fp32                                           |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_special_values                                        |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_storage_offset                                        |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_fallback                                              |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_scalar_delegates                                      |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                      | test_nan_to_num_hygon_metadata_delegates                                    |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_graph_operator_registration                                        |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_compiled_cuda_graph_replays_new_values                             |      0 |      0 |       1 |        1 |
| tests/test_neg_backward.py                                    | test_neg_nan_payloads_and_signaling_bits                                    |      0 |      0 |       1 |        1 |
| tests/test_normal_backward.py                                 | test_nondefault_stream                                                      |      0 |      0 |       1 |        1 |
| tests/test_numpy_T.py                                         | test_numpy_T_lazy_conj_bit_forwarded                                        |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_int64_index                                           |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_dynamic_function_with_multiprocess                                     |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_tensor                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_tensor_scalar                                      |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_broadcast                                          |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_elementwise_mixed_real_complex                                 |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_tensor                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_tensor_scalar                                            |      0 |      0 |       1 |        1 |
| tests/test_pointwise_dynamic.py                               | test_complex_cross_broadcast                                                |      0 |      0 |       1 |        1 |
| tests/test_real.py                                            | test_real_autograd_view_relation                                            |      0 |      0 |       1 |        1 |
| tests/test_real.py                                            | test_real_conjugate_nonleaf_inplace_view_replay                             |      0 |      0 |       1 |        1 |
| tests/test_scatter_backward.py                                | test_prepared_current_stream_and_hooks                                      |      0 |      0 |       1 |        1 |
| tests/test_post_layer_norm_residual.py                        | test_post_layer_norm_residual_backward_large_normalized_shape               |      0 |      1 |       0 |        1 |
| TOTAL                                                         |                                                                             |    559 |      1 |      93 |      653 |
|                     filepath                     |                            function                            | passed | skipped | SUBTOTAL |
| ------------------------------------------------ | -------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_sort.py                               | test_sort                                                      |      1 |       0 |        1 |
| tests/test_sort.py                               | test_packed_merge_reuses_int64_index_buffer                    |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort_stable                                               |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort_stable_odd_hiddensize                                |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py | test_sparse_compressed_tensor_with_dims                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py | test_sparse_compressed_tensor_with_dims_zero_nnz               |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py | test_sparse_compressed_tensor_with_dims_fill_matches_validated |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_single_diagonal                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_multiple_diagonals                                |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_various_offsets                                   |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_non_square                                        |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_empty                                             |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_layouts                                           |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_1d_scalar_promotion                               |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_offsets_dtype                                     |      1 |       0 |        1 |
| tests/test_spdiags.py                            | test_spdiags_duplicate_offsets                                 |      1 |       0 |        1 |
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
| tests/test_sym_size.py                           | test_sym_size                                                  |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_fwd                                            |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_fwd_n1                                         |      1 |       0 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_bwd                                            |      1 |       0 |        1 |
| tests/test_threshold_backward_.py                | test_threshold_backward_                                       |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_1d                                            |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_same_shape                                    |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_dim                                           |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_non_contiguous                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_broadcasting                                  |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_mismatched_length                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_invalid_dim                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_empty_dim_skips_length_check                  |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_zero_size                                     |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_mixed_dtype                                   |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_y_broadcasting                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_pair_broadcasting                             |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_backward_empty                                |      1 |       0 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_registered                                    |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide                                               |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_broadcast_singleton_axis                      |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_inplace_router_normalization                  |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_                                              |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_out                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_scalar                                 |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_scalar_                                |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_scalar_tensor                                 |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_dispatch                               |      1 |       0 |        1 |
| tests/test_true_divide.py                        | test_true_divide_tensor_inplace_dispatch                       |      1 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform_                                                  |      1 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform                                                   |      1 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform_rejects_inverted_interval                         |      1 |       0 |        1 |
| tests/test_uniform.py                            | test_uniform_upper_bound_zero                                  |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_vjp                                                       |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_registered_forward_backward                               |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_broadcast_integer_indices                                 |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_index_autograd                                            |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_backward_bounds_atomic_writes                             |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_cpu_index_and_input_version                               |      1 |       0 |        1 |
| tests/test_unsafe_index_backward.py              | test_registered_unsafe_index_gradient                          |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_aa.py              | test_upsample_bicubic2d_aa_backward                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                 | test_upsample_nearest1d                                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward                        |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_max_dim                |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py | test_value_selecting_reduction_backward_min_dim                |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_fresh_tensor                                      |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_bumps_on_inplace_ops                              |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_inplace_under_no_grad                             |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_views_share_base_counter                          |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_noncontiguous_and_strided_views                   |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_dtype_sweep                                       |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_sparse_layouts                                    |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_inference_mode_raises                             |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_meta_tensor                                       |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_matches_reference_table                           |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_dispatch_sentinel_composite_key                   |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_disjoint_from_native_neighbors                    |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_non_tensor_input                                  |      1 |       0 |        1 |
| tests/test_version.py                            | test_version_bump_sequence_matches_native                      |      1 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_                                                    |      1 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_special_values_                                     |      1 |       0 |        1 |
| tests/test_xlogy_.py                             | test_xlogy_tensor_scalar_                                      |      1 |       0 |        1 |
| tests/test_sort.py                               | test_sort_scalar                                               |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_empty                                                |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_invalid_dim                                          |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_singleton_does_not_alias_input                       |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_singleton_noncontiguous_input                        |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_rejects_oversized_logical_extent                     |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_preserves_signed_zero_bits                           |      0 |       1 |        1 |
| tests/test_sort.py                               | test_mthreads_fp32_merge_matches_native_nan_and_signed_zero    |      0 |       1 |        1 |
| tests/test_sort.py                               | test_sort_nan_ordering_is_path_independent                     |      0 |       1 |        1 |
| tests/test_sort.py                               | test_hygon_radix32_preserves_nan_and_signed_zero               |      0 |       1 |        1 |
| tests/test_sort.py                               | test_metax_radix_preserves_nan_and_signed_zero                 |      0 |       1 |        1 |
| tests/test_sort.py                               | test_metax_dense_int64_merge_large_row_ties                    |      0 |       1 |        1 |
| tests/test_sort.py                               | test_hygon_long_wide_int64_key_path                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w                            |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out_of_domain              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out                        |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_small_int                  |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_rejects_fp8                |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out_small_int              |      0 |       1 |        1 |
| tests/test_special_chebyshev_polynomial_w.py     | test_special_chebyshev_polynomial_w_out_rejects_fp8            |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_complex                                       |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_float_tensor                                  |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_int_tensor                                    |      0 |       1 |        1 |
| tests/test_sub.py                                | test_sub_complex_int_scalar                                    |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_fwd_vs_te                                      |      0 |       1 |        1 |
| tests/test_te_rmsnorm.py                         | test_te_rmsnorm_bwd_vs_te                                      |      0 |       1 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_fp64                                          |      0 |       1 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_complex                                       |      0 |       1 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_complex_mixed                                 |      0 |       1 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_backward                                      |      0 |       1 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_backward_single_point                         |      0 |       1 |        1 |
| tests/test_trapezoid.py                          | test_trapezoid_x_registered_complex                            |      0 |       1 |        1 |
| TOTAL                                            |                                                                |    119 |      32 |      151 |
