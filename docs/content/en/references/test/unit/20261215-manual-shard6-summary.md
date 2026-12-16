|                         filepath                         |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| -------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                      | test_default_candidate_is_the_current_public_export                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_reference_candidate_does_not_lookup_the_public_export                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_missing_reference_is_explicit_before_any_candidate_lookup            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_omitted_reference_and_nested_mode_restoration                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_real_hooks_ref_mode_full_grid_and_call_report                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_real_hooks_default_and_external_overrides                            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_missing_declaration_fails_only_when_enabled_and_selected             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_missing_or_unused_contract_cannot_pass                               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_fixture_calls_do_not_replace_body                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_fixture_contract_errors_are_failed_in_json                           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_valid_reference_capability_skip_is_not_validation                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_actual_benchmark_methods_require_reference_invocation                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                      | test_options_are_validated_only_when_enabled                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_stable_state_skips_mode_resolution_and_device_changes_recheck        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_expired_auto_failure_invalidates_dispatch_even_after_idle            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_environment_changes_recheck_and_removal_restores_state               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_changed_mode_clears_compiled_entries                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_failed_resolution_is_not_cached                                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_api_include_state_and_registry_changes_invalidate                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_live_mode_switches_preserve_default_cost_and_expanded                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_invalid_live_setting_raises_until_fixed                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_explicit_default_ignores_irrelevant_model_and_include_changes        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_model_source_is_not_a_mode_selection_dependency                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py              | test_auto_fuse_invalidates_all_entries_for_the_same_model                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_status_uses_stderr_and_flush                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_exception_chain_redacts_url_secrets                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_status_closed_stream_does_not_fail                                   |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                          | test_addmm_activation                                                     |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                          | test_addmm_activation_out                                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual                                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_alias                                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_level                                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_non_float_dtypes                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_no_active_level                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_shape_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_double_dual_rejected                             |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_dispatch_stability                               |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_requires_grad_primal                             |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_reentry_guard_requires_inference_mode            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_inference_mode                                   |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                 | test_accuracy__make_dual_registration_wiring                              |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                    | test_sobol_engine_scramble_                                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_shapes                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_dim_forms                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_dim_forms_large                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_zero_nnz_and_zero_axis                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_stored_offsets                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_out                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_uncoalesced_self                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_duplicate_coordinates                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_copy_special_values                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_regather_rejects_non_float_dtypes               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_negative_dense_self                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_negative_out_of_range_dim                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_negative_aliased_dim                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                       | test_sparse_sum_backward_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos_backward_registered_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos_backward_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos_backward_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                       | test_acos_backward_fused_kernel_count                                     |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                        | test_adaptive_max_pool1d_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                        | test_adaptive_max_pool1d_list_output_size                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                        | test_adaptive_max_pool1d_edge_cases                                       |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                               | test_add_rms_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                     | test_addmm_                                                               |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_backward_preserves_forward_view_semantics                      |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_backward_single_kernel                                         |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_view_metadata                                                  |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_view_mutation_propagates                                       |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                      | test_alias_view_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax                                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_accuracy_aminmax_no_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_zero                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_inf                                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_int                                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test__aminmax_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_nan                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_out_resizes_and_aliases                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_out_rejects_mismatch                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_underscore_aminmax_empty_matches_aten                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_coordinate_view                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_no_dim_strided                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_ties                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_zero_ties_in_tail                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_selective_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_noncontiguous_and_nan                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                    | test_aminmax_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                     | test_arange                                                               |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                     | test_arange_default_floating_dtype                                        |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                     | test_arange_fp64_scalar_bits                                              |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                     | test_arange_scalar_conversion_and_length                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2                                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_                                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2__integer_rejects                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_integer                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_all_integer                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_boundary_values                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2_zero_size                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2__range                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                    | test_arctan2__noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_default_storage_offset                      |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_out_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_out_resizes                                 |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_out_aliases_input                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                   |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_float8_byte_path                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                            | test_accuracy_as_strided_copy_out_float8_byte_path                        |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                             | test_atan2_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                             | test_atan2_backward_singular                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                             | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                             | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                             | test_atan2_backward_bf16_broadcast_rounding                               |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                   | test_attention_mask_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                   | test_attention_mask_broadcast_graph                                       |      1 |      0 |       0 |        1 |
| tests/test_attention_mask_broadcast.py                   | test_attention_mask_broadcast_gqa                                         |      1 |      0 |       0 |        1 |
| tests/test_bartlett_window.py                            | test_bartlett_window                                                      |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py             | test_batch_norm_impl_index_backward_train                                 |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py             | test_batch_norm_impl_index_backward_eval                                  |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_impl_index_backward.py             | test_batch_norm_impl_index_backward_empty                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                         | test_bitwise_and_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_and_scalar.py                         | test_bitwise_and_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                          | test_bitwise_or_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_tensor.py                          | test_bitwise_or_tensor_                                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm                                                                  |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_out                                                              |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_dimensions                                                 |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_out_empty_dimensions                                             |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_dimensions_reject_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_inner_dimension                                            |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_out_preserves_selected_storage                                   |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_rejects_out_of_incompatible_dtype                                |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_launch_grid_above_z_limit                                        |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_preserves_backend_keyword_arguments                              |      1 |      0 |       0 |        1 |
| tests/test_bmm.py                                        | test_bmm_empty_expanded_output                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double                                                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_strided                                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_special_values                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_integer_limits                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_autograd                                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_complex                                                  |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_negative_view                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_cpu                                                      |      1 |      0 |       0 |        1 |
| tests/test_cast_Double.py                                | test_cast_Double_sparse                                                   |      1 |      0 |       0 |        1 |
| tests/test_cauchy.py                                     | test_cauchy_accuracy                                                      |      1 |      0 |       0 |        1 |
| tests/test_cauchy.py                                     | test_cauchy_out_accuracy                                                  |      1 |      0 |       0 |        1 |
| tests/test_cauchy.py                                     | test_cauchy_reproducibility                                               |      1 |      0 |       0 |        1 |
| tests/test_cauchy.py                                     | test_cauchy_large_tensors                                                 |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                       | test_celu                                                                 |      1 |      0 |       0 |        1 |
| tests/test_celu.py                                       | test_celu_                                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                      | test_cholesky_solve_helper                                                |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                      | test_cholesky_solve_helper_layouts                                        |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                      | test_cholesky_solve_helper_batch_strides                                  |      1 |      0 |       0 |        1 |
| tests/test_cholesky_solve_helper.py                      | test_cholesky_solve_helper_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                  | test_clamp_min                                                            |      1 |      0 |       0 |        1 |
| tests/test_clamp_min.py                                  | test_clamp_min_                                                           |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                     | test_col2im                                                               |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                     | test_col2im_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                     | test_col2im_backward_large_rows                                           |      1 |      0 |       0 |        1 |
| tests/test_col2im.py                                     | test_col2im_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_conj.py                                       | test_conj                                                                 |      1 |      0 |       0 |        1 |
| tests/test_conj.py                                       | test__conj                                                                |      1 |      0 |       0 |        1 |
| tests/test_conv2d.py                                     | test_conv2d                                                               |      1 |      0 |       0 |        1 |
| tests/test_conv2d.py                                     | test_conv2d_padding                                                       |      1 |      0 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_conv_transpose2d_rejects_triplet_hyperparameters                     |      1 |      0 |       0 |        1 |
| tests/test_copysign_.py                                  | test_copysign_                                                            |      1 |      0 |       0 |        1 |
| tests/test_count_nonzero.py                              | test_count_nonzero                                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_identity                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_fp64_precision                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out_resizes                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out_non_contiguous                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_affine_grid_generator.py                | test_cudnn_affine_grid_generator_out_rejects                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                 | test_cudnn_convolution_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution_backward.py                 | test_cudnn_convolution_backward_shape_and_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                     | test_cummax                                                               |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                     | test_cummax_with_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_cummax.py                                     | test_cummaxmin_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                       | test_cumulative_trapezoid                                                 |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                       | test_cumulative_trapezoid_large                                           |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                       | test_cumulative_trapezoid_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_cumulative_trapezoid.py                       | test_cumulative_trapezoid_dx                                              |      1 |      0 |       0 |        1 |
| tests/test_dgeglu.py                                     | test_dgeglu                                                               |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                  | test_diagonal_scatter_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                  | test_diagonal_scatter_backward_autograd                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                  | test_diagonal_scatter_backward_misaligned_storage_offset                  |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                  | test_diagonal_scatter_backward_identical_dims_raise                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                  | test_diagonal_scatter_backward_empty_diagonal                             |      1 |      0 |       0 |        1 |
| tests/test_diagonal_scatter_backward.py                  | test_diagonal_scatter_backward_use_gems_entry                             |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                 | test_accuracy_dim_arange                                                  |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                 | test_accuracy_dim_arange_multi_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                 | test_accuracy_dim_arange_empty                                            |      1 |      0 |       0 |        1 |
| tests/test_dim_arange.py                                 | test_accuracy__dim_arange_error_behavior                                  |      1 |      0 |       0 |        1 |
| tests/test_dreglu.py                                     | test_dreglu                                                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_views                                            |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_invalid_size                                     |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_negative_dimension_message                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_pin_memory_ignored                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_non_strided_layout_rejected                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_dtype_matrix                                 |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_resizes_mismatched_out                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_non_contiguous_gapped                        |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_transposed_view                              |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_complex_gapped                               |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_zero_size                                    |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_cpu                                          |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_cpu_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_zero_tensor_rejected                         |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_requires_grad_rejected                       |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_meta                                         |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_negative_size                                |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_registered_dispatch_path                         |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_registered_dispatch_path                     |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_dispatch_non_contiguous                      |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_dispatch_complex                             |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_dispatch_complex_non_contiguous              |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_dispatch_zero_tensor_rejected                |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_downstream_dispatch                              |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_inplace_view_rejected                            |      1 |      0 |       0 |        1 |
| tests/test_efficientzerotensor.py                        | test_efficientzerotensor_out_dispatch_resize_growth                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_per_sample_weights_backward.py  | test_embedding_bag_per_sample_weights_backward                            |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized                                   |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_axis                              |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_float_zero_points                 |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_device_default_cpu                |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_memory_format                     |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_requires_quantized_dtype          |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_rejects_bad_qparams               |      1 |      0 |       0 |        1 |
| tests/test_empty_per_channel_affine_quantized.py         | test_empty_per_channel_affine_quantized_rejects_string_memory_format      |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                            | test_erfinv_backward_bit_exact                                            |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                            | test_erfinv_backward_autograd                                             |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                            | test_erfinv_backward_non_contiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                            | test_erfinv_backward_boundary                                             |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                            | test_erfinv_backward_lowp_tail_bit_exact                                  |      1 |      0 |       0 |        1 |
| tests/test_erfinv_backward.py                            | test_erfinv_backward_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine                           |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_grad_factor               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask                   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_boundaries        |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_out               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_noncontiguous     |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_accuracy_fake_quantize_per_tensor_affine_cachemask_empty             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine_cachemask.py  | test_fake_quantize_per_tensor_affine_cachemask_invalid_qparams            |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                 | test_fft_irfftn                                                           |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                 | test_fft_irfftn_complex32                                                 |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                 | test_fft_irfftn_complex128                                                |      1 |      0 |       0 |        1 |
| tests/test_fft_irfftn.py                                 | test_fft_irfftn_default_s                                                 |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_flash_attention_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_flash_attention_backward_dim_sweep                                   |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_flash_attention_backward_cpu_oracle                                  |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_flash_attention_backward_native_dropout                              |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_flash_attention_backward_empty_gems_cpu_oracle                       |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_scaled_dot_product_cudnn_attention_backward                          |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_scaled_dot_product_cudnn_attention_backward_dense_empty_cumseq       |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_efficient_attention_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_scaled_dot_product_efficient_attention_backward                      |      1 |      0 |       0 |        1 |
| tests/test_flash_attention_backward.py                   | test_scaled_dot_product_flash_attention_backward                          |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor                                                                |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_                                                               |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_value_ranges                                                   |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_params                                                         |      1 |      0 |       0 |        1 |
| tests/test_floor.py                                      | test_floor_broadcast                                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_abs_inplace_fast_path                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_abs_inplace_fallback_cases                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_abs_inplace_int_fallback                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_abs_inplace_writes_through_view                              |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_abs_inplace_registration_is_live                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_abs_inplace_rejects_empty_list                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_fast_path                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_half_to_even                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_large_magnitude                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_fallback_cases                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_writes_through_view                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_registration_is_live                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_round_inplace_rejects_empty_list                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_sign_inplace_fast_path                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_sign_inplace_fallback_cases                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_sign_inplace_int_fallback                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_sign_inplace_writes_through_view                             |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_sign_inplace_registration_is_live                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_abs_round_sign.py                     | test_foreach_sign_inplace_rejects_empty_list                              |      1 |      0 |       0 |        1 |
| tests/test_frac.py                                       | test_frac                                                                 |      1 |      0 |       0 |        1 |
| tests/test_frac.py                                       | test_frac_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_frac.py                                       | test_frac_backward_dispatch_registration                                  |      1 |      0 |       0 |        1 |
| tests/test_full_like.py                                  | test_full_like                                                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rng_bridge_build_failure                               |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_python_reservation_matches_native                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_python_reservation_contract                            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout                                                        |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_layout                                                 |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_replay_and_independence                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_word_increment                               |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_counter_carry                                |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_generator_offset_overflow_leaves_state_unchanged       |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_default_generator_replay                               |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_empty_default_rng                                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rejects_nonfloating_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rejects_wrong_generator_device                         |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_concurrent_generator_reservations                      |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_reservations_interoperate_with_native_rand             |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_aten_autograd_uses_gems                                |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_checkpoint_replays_default_rng                         |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_rejects_graph_capture_without_consuming_rng            |      1 |      0 |       0 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_gather_block_quantized.py                     | test_gather_block_quantized                                               |      1 |      0 |       0 |        1 |
| tests/test_gelu_and_mul.py                               | test_gelu_and_mul                                                         |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                    | test_greater                                                              |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                    | test_greater_scalar                                                       |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                    | test_greater_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_greater.py                                    | test_greater_scalar_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d_backward.py                   | test_grid_sampler_3d_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                         | test_gt                                                                   |      1 |      0 |       0 |        1 |
| tests/test_gt.py                                         | test_gt_scalar                                                            |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                | test_hardsigmoid_                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                | test_hardsigmoid__non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                | test_hardsigmoid__special_values                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                | test_hardsigmoid                                                          |      1 |      0 |       0 |        1 |
| tests/test_hardsigmoid.py                                | test_hardsigmoid_out                                                      |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_same_tensors                                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_different_tensors_same_shape                 |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_view_of_same_storage                         |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_as_strided_views                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_different_dtypes                             |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_different_shapes_different_storages          |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_empty_tensors                                |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_non_contiguous                               |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_chunk_views                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_dtype_sweep                                  |      1 |      0 |       0 |        1 |
| tests/test_has_same_storage_numel.py                     | test__has_same_storage_numel_dispatch_stability                           |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                | test_histogramdd_basic                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                | test_histogramdd_with_range                                               |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                | test_histogramdd_density                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                | test_histogramdd_empty                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                | test_histogramdd_degenerate_range                                         |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                     | test_hypot_                                                               |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                   | test_special_gammaincc                                                    |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                   | test_igammac_                                                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_tensor_value                                              |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_duplicate_index                                           |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_large_row_fill                                            |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_grid_stride                                               |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_noncontiguous_int32_inplace                               |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                 | test_index_fill_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test_indices_copy_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_out_noncontiguous_out                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                               | test__indices_copy_noncoo_layout_raises_not_implemented                   |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                 | test_ior_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                   | test_isfinite                                                             |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                       | test_ixor_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm                                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm                                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_fp32_affine                                               |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_statistics                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_statistics_dtype_matches_aten                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_large_m                                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_output_mask                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_from_forward                                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_fp32_statistics                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_nvidia_paths                                              |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_fp32_affine_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_empty_rows                                                |      1 |      0 |       0 |        1 |
| tests/test_leaky_relu_backward_.py                       | test_leaky_relu_backward_                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_uses_process_local_lock                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_replaces_inherited_lock                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_fork_child_first_calls_share_one_lock                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_environment_controls_operator_selection                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_environment_matrix                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_defers_missing_package_handling_to_policy                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_public_operator_selection                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtune_registered_include_group                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_legacy_fallback_honors_operator_include                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_expanded_request_does_not_probe_platform_package                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_operator_rejects_invalid_cost_model_setting                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_disabled_flagtune_does_not_probe_platform_package                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_tuning_mode_prefers_cost_model_when_both_enabled             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuning_mode_rejects_non_binary_environment_values                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_libtuner_switches_default_expanded_and_cost_model            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libtuner_apply_defers_model_availability_to_policy                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_official_triton_libtuner_uses_unadapted_routes                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_decorator_cascade                                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_pass_kernel_arg_via_kw                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_kernel_arg_apply_default                                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_threadsafety                                                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_descriptor_cache_key_uses_resolved_type                              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_descriptor_cache_key_without_descriptor_module                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_model_bundle_missing_error_supports_older_flagtree                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_without_vendor_hook                                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_with_hygon_backend                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_normalizes_descriptor_arguments                         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_run_normalizes_keyword_descriptors                          |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_orders_specialization_then_dns_then_constexpr           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_key_buckets_integers_by_triton_width                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_launch_options_key_selects_compile_options                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libentry_run_separates_compile_options                               |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_hash_generation                                                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_hash_changes_when_dependency_modified                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_is_bypassed_when_expanded_flagtune_is_enabled        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_official_triton_treats_model_annotation_as_unadapted                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_operator_fuse_invalidates_existing_dispatch_caches                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_legacy_fallback_prunes_and_restores_tuner_state                      |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_is_bypassed_when_cost_model_is_disabled              |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_rejects_illegal_launches                                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_bench_treats_backend_compile_error_as_non_candidate                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_bench_still_raises_backend_compile_error_when_strict                 |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_cost_model_policy                                       |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_cost_model_retries_pruned_expanded_space                             |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_success_count_tracks_finite_uncached_benchmarks            |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_key_preserves_raw_shape_and_scopes_timing_protocol         |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_ordinary_libtuner_keeps_legacy_benchmark_arguments                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_cost_model_protocol_stays_explicit                                   |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_replay_fallback_reuses_event_config_cache_namespace                  |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_config_cache_namespace_separates_replay_protocols                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_adapted_config_cache_namespace_separates_tuning_modes                |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_config_reuses_kernel_context_and_bypasses_caches           |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_run_holds_tensor_arguments_weakly                                    |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_benchmark_config_rejects_released_tensor_context                     |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_libcache_vllm_signal_scenario                                        |      1 |      0 |       0 |        1 |
| tests/test_libentry.py                                   | test_tuner_releases_input_after_failure                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_noncontiguous_input_and_out                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_rejects_different_input_ranks                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_cross.py                               | test_linalg_cross_conjugated_view                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                              | test_linalg_inv_ex                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                              | test_linalg_inv_ex_singular                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_inv_ex.py                              | test_linalg_inv_ex_check_errors                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor_zero_pivot                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_factor.py                           | test_linalg_lu_factor_zero_pivot_no_pivot_dense                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_2d                                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_2d_keepdim                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_batch                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_batch_nondefault_dim                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_dtype_param                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_large                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_1d_rejected                                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_same_dim_rejected                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_unsupported_ord_rejected                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_public_api                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_rank_deficient                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_invalid_input                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_out_noncontiguous_buffers                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_linalg_svd_full_matrices                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_linalg_svd_reduced                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_linalg_svd_batched                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_linalg_svd_orthonormal                                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_full_matrices                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_reduced                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_batched                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_compute_uv_false                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_orthonormal                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_driver                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test__linalg_svd_driver_checked_before_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward_matches_native                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward_s_only                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward_none_grads                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward_repeated_values_nan                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                 | test_accuracy_linalg_svd_backward_forward_unchanged                       |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | test_linspace                                                             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_dtype_and_endpoints                         |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_cpu_allocation_options                      |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_default_and_meta_device                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                      |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_existing_step_rejection                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_meta_endpoints                              |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation               |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_meta_allocation_options                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                   | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                 |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                                | test_log_sigmoid                                                          |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                | test_logical_and                                                          |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                | test_logical_and_                                                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_accuracy_logsumexp_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_logsumexp_backward_matches_aten_composite                            |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_accuracy_logsumexp_backward_large_and_neg_inf                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_accuracy_logsumexp_backward_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_accuracy_logsumexp_backward_empty_reduction                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_logsumexp_backward_no_grad_input                                     |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_accuracy_logsumexp                                                   |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                  | test_logsumexp_backward_high_rank_and_duplicate_dims                      |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack                                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_unpack_data_false                                          |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_unpack_pivots_false                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_batched                                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_backward_entry                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_backward_batched                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_backward_nondifferentiable_outputs                         |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                  | test_lu_unpack_backward_dispatch                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_                                                         |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_mutual_broadcast_and_wide_values                         |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_precise_scalar_and_complex                               |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_inplace_view_preserves_outside_storage                   |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_graph_reads_changed_scalar_and_mask                      |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_tensor_checked_conversion_before_writes                  |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_fp64_scalar_overflow_checked                             |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_legal_tensor_checked_conversions                         |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_negative_floating_scalar_to_uint8_rejected               |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_complex_lazy_views                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                | test_masked_fill_complex_aliasing_device_scalar_is_snapshotted            |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                            | test_matmul_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                            | test_matmul_backward_self_only                                            |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                            | test_matmul_backward_other_only                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                 | test_max_pool1d                                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                 | test_max_pool1d_default_stride                                            |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum                                                              |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_cpu_scalar_operand                                           |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_cpu_scalar_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_rejects_non_scalar_cpu_operand                               |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_ties                                                |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_signed_zeros                                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_single_sided                                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_broadcast                                           |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_mixed_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_float64                                             |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                    | test_maximum_backward_empty_broadcast                                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_shape                               |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_padding                             |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_stride                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_groups                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_bad_input_size                          |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_none_operand                            |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_dense_operand                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim                                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_int_dtype                                                    |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_intlist_overload                                             |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_identity                                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_result_aliases_input                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_non_contiguous_input                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_empty_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_out_of_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_destination_out_of_range                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_length_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_repeated_axis                                                |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                    | test_movedim_0d_out_of_range                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_empty_batch                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_nan_and_inf                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_large_class_watchdog_path             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_large_class_full_target               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_large_class_duplicate                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_large_class_duplicate_tail            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_large_class_empty_prefix              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_large_class_bucket_boundaries         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_many_rows_target_length_reduce        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_invalid_target_values_raise           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_invalid_target_metadata_raises        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_invalid_input_shape_raises            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_backward                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_backward_dtypes                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py             | test_multilabel_margin_loss_forward_backward_single_kernel                |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_.py                                | test_nan_to_num_                                                          |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_.py                                | test_nan_to_num__low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                       | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                       | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                       | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                       | test_nondefault_stream                                                    |      1 |      0 |       0 |        1 |
| tests/test_native_norm.py                                | test_native_norm                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py  | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py             | test_nested_tensor_from_tensor_list                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py             | test_dispatch_reaches_gems_impl                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_basic                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_batch_sizes                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_with_lengths                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_minmax_seqlen                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_ragged_idx                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                    | test_nested_view_from_jagged_int32_offsets                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                            | test_model_loaded_once_per_version                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                            | test_proposer_cache_separates_outer_package_versions                      |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                           | test_bf16_stable_rows                                                     |      0 |      0 |       1 |        1 |
| tests/test_bf16_stable_rows.py                           | test_torch_sort_stable_dispatches_bf16_rows                               |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8                                                         |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_channel_graph                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_channel_layouts                                         |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_large_stride                                            |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_dispatch_graph                                          |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_bmm_w8a8_fp8_empty_channel                                           |      0 |      0 |       1 |        1 |
| tests/test_bmm.py                                        | test_mthreads_bmm_large_batch_routes_to_flattened_fma                     |      0 |      0 |       1 |        1 |
| tests/test_convolution_double_backward.py                | test_convolution_double_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_fake_quantize_learnable_per_channel_affine.py | test_fake_quantize_learnable_per_channel_affine_transposed                |      0 |      0 |       1 |        1 |
| tests/test_flash_attention_backward.py                   | test_flash_attention_backward_saved_state_arithmetic_range                |      0 |      0 |       1 |        1 |
| tests/test_fused_dropout.py                              | test_fused_dropout_large_64bit_indexing                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_native_layer_norm_mthreads_outlier_mean                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_backward_mthreads_vendor_dispatch                         |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_contract                                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_strides                                                    |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_special_values                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_real_shape                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_errors                                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_exact_segments                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_core_shapes                                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layernorm_large_normalized_extents                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                 | test_layer_norm_saved_statistics_backward                                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_flagtree_policy_uses_cost_model_by_default_for_adapted_operator      |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_enabled_flagtree_policy_propagates_contract_failures                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_cost_model_failures_fuse_only_auto                                   |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_auto_source_failure_warns_once_retries_and_recovers                  |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_cost_model_singleton_does_not_load_or_swallow_legacy_failure         |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_flagtree_proposer_cache_tracks_resolved_model_version                |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_strict_prune_auto_missing_model_retries_legacy_space                 |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_hopper_mm_config_compiles_without_runtime_registration               |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_mul_config_compiles_and_binds_runtime_kernels                        |      0 |      0 |       1 |        1 |
| tests/test_libentry.py                                   | test_libcache_concurrent_write_on_signal                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_edge                                                                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_matrix_norm.py                         | test_out                                                                  |      0 |      0 |       1 |        1 |
| tests/test_linalg_polar.py                               | test_linalg_polar_dispatcher                                              |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                | test_metax_masked_fill_broadcast_expands_input                            |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                | test_metax_masked_fill_preserves_dtype_precision                          |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                | test_metax_masked_fill_rejects_invalid_arguments                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_public_linear_rejects_mismatched_k_before_launch                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_public_linear_valid_dimensions_match_reference                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_public_linear_matches_fp64_and_keeps_default_configs                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_public_linear_registered_aten_path                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_tuned_linear_capture_and_two_replays                                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_parameter_metadata_and_values_preserved                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_public_selection_exclusion_branches                                  |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_selection_metadata_rejections                                        |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_tuned_numerical_boundaries                                           |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                               | test_tuned_nonfinite_inputs                                               |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight                                         |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_size_inferred                           |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_params                                  |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_out                                     |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_special_values                          |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py               | test_mkldnn_reorder_conv2d_weight_rejects_backward                        |      0 |      0 |       1 |        1 |
| tests/test_conv_transpose2d.py                           | test_accuracy_conv_transpose2d_supported                                  |      0 |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_accuracy_conv_transpose2d_extended_parameters                        |      0 |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_conv_transpose2d_invalid_groups_raise                                |      0 |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_conv_transpose2d_invalid_arguments_raise                             |      0 |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_conv_transpose2d_unsupported_dtype_raise                             |      0 |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_conv_transpose2d_unbatched_3d_matches_pytorch                        |      0 |      1 |       0 |        1 |
| tests/test_conv_transpose2d.py                           | test_conv_transpose2d_noncontiguous_tensors_match_pytorch                 |      0 |      1 |       0 |        1 |
| TOTAL                                                    |                                                                           |    631 |      7 |      58 |      696 |
|                       filepath                       |                                 function                                 | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nll_loss2d.py                             | test_nll_loss2d                                                          |      1 |       0 |        1 |
| tests/test_nll_loss2d.py                             | test_nll_loss2d_backward                                                 |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_coo_plain                                                       |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_coo_hybrid                                                      |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_matches_values_formula                                          |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_empty                                                           |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_single_entry                                                    |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_uncoalesced                                                     |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_zero_values_still_count                                         |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_compressed_layouts                                              |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_compressed_batched                                              |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_compressed_zero_nnz                                             |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_dense_raises                                                    |      1 |       0 |        1 |
| tests/test_nnz.py                                    | test_nnz_dispatch_stability                                              |      1 |       0 |        1 |
| tests/test_normal_functional.py                      | test_normal_functional                                                   |      1 |       0 |        1 |
| tests/test_ones.py                                   | test_ones                                                                |      1 |       0 |        1 |
| tests/test_ones.py                                   | test_ones_empty                                                          |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                   | test_pack_padded_sequence                                                |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                   | test_pack_padded_sequence_ragged_lengths                                 |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_registers_operators_to_torch_ops_namespace                          |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_idempotent_multiple_calls                                           |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_callable                                               |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_with_clamp_callable                                    |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_rms_norm_callable                                                   |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_dtypes                                                 |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                       | test_silu_and_mul_shapes                                                 |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse                                                            |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_rcond                                                      |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_batch_above_cuda_grid_y_limit                              |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_empty                                                      |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_rcond_and_rank_deficiency                                  |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_nonfinite                                                  |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_invalid_input                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_autograd                                                   |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_large_multitile_and_moore_penrose                          |      1 |       0 |        1 |
| tests/test_pinverse.py                               | test_pinverse_non_diagonal_difficult_inputs                              |      1 |       0 |        1 |
| tests/test_polar.py                                  | test_polar                                                               |      1 |       0 |        1 |
| tests/test_prod.py                                   | test_prod                                                                |      1 |       0 |        1 |
| tests/test_prod.py                                   | test_prod_dim_int                                                        |      1 |       0 |        1 |
| tests/test_prod.py                                   | test_prod_dim_multi_tile                                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor                                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out                                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_half_way_values                                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_non_contiguous                                  |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_rejects_non_float32                             |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_empty                                           |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_dtype_mismatch                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_shape_mismatch                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_memory_format                                   |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_public_entry_keeps_layout                       |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_zero_point_range                                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_contiguous_unchanged                            |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_matches_native_layout                       |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_preserves_offset_and_strides                |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_mismatched_qparams                          |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_rejects_per_channel_out                     |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_aliasing_input                              |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_uses_triton_not_native_copy                 |      1 |       0 |        1 |
| tests/test_quantize_per_tensor.py                    | test_quantize_per_tensor_out_rejects_internally_overlapping_out          |      1 |       0 |        1 |
| tests/test_rand.py                                   | test_rand                                                                |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel                                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_contiguous_view_path                                          |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_copy_path                                                     |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_copy_path_ranks                                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_complex                                                       |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_lazy_conj_bit_kept_on_view_path                               |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_neg_materialized_value                                        |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_autograd                                                      |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_rejects_non_tensor                                            |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_rejects_sparse_layout                                         |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d                                                    |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_list_padding                                       |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_empty_padding                                      |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_4d_input                                           |      1 |       0 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_out                                                |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm                                                              |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_                                                             |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward                                                     |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_bfloat16_dot_rounding                               |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_unclipped                                           |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_registered_dispatch                                 |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_renorm.py                                 | test_renorm_backward_single_kernel                                       |      1 |       0 |        1 |
| tests/test_replication_pad3d.py                      | test_replication_pad3d                                                   |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_grow                                          |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_identity                                      |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_to_dense_dims                           |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_empty_change_dims                             |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_nonempty_dense_template_raises                |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__coo_shrink_raises                                 |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__unsupported_layouts                               |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__storage_alias                                     |      1 |       0 |        1 |
| tests/test_resize_as_sparse_.py                      | test_resize_as_sparse__hybrid                                            |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell                                              |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_non_contiguous                               |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_zero_sized                                   |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_invalid_input                                |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_complex_rejected                             |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_autograd_graph                               |      1 |       0 |        1 |
| tests/test_rnn_relu_cell.py                          | test_accuracy_rnn_relu_cell_keyword_arguments                            |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack                                                           |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_zero_sized_trailing_dims                                  |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_memory_format                                             |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_mixed_dtype_promotion                                     |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out                                                       |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_memory_format                                         |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_non_contiguous                                        |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_resize                                                |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_dtype_cast                                            |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_non_castable_dtype_raises                             |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_device_mismatch_raises                                |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_out_overlapping_input_raises                              |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_shape_mismatch_raises                                     |      1 |       0 |        1 |
| tests/test_row_stack.py                              | test_row_stack_empty_list_raises                                         |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt                                                               |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_                                                              |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward                                                      |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_registered_dispatch                                  |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_noncontiguous                                        |      1 |       0 |        1 |
| tests/test_rsqrt.py                                  | test_rsqrt_backward_single_kernel                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_flash_attention                                  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_legacy                                 |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_legacy_backward                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_square_qk_even_mn                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_nonsquare_qk                           |      1 |       0 |        1 |
| tests/test_select_backward.py                        | test_select_backward                                                     |      1 |       0 |        1 |
| tests/test_select_backward.py                        | test_select_backward_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_select_backward.py                        | test_select_backward_small_and_edge                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_normal                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_with_zero_size                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_normal                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_with_zero_size                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_normal                                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_with_zero_size                                       |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_stride_order                                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape_empty                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape1                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape2                                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride_empty                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride1                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride2                                                |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous_empty                                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous1                                                   |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_tile_size                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_num_warps                                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_contiguous                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_transposed_is_not_viewable                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_keeps_transposed_layout                              |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_unit_dims_any_stride                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_scalar_and_empty                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_matches_torch_view                                   |      1 |       0 |        1 |
| tests/test_sinc.py                                   | test_sinc                                                                |      1 |       0 |        1 |
| tests/test_sinc.py                                   | test_sinc_                                                               |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward                                                |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_dispatches_to_gems                             |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_output_mask_combinations                       |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_float64_exact                                  |      1 |       0 |        1 |
| tests/test_sobol_engine_ff_.py                       | test_sobol_engine_ff_                                                    |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_softshrink_boundaries                                               |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_mixed_dtype_contract                                       |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_integral_promotion                                         |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_scalar_precision                                           |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_registered_backward_schema                                          |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_out_partial_overlap                                                 |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_pointwise_autograd                                                  |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_native_out                                                          |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe                                            |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_dtype                                      |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_skips_index_validation                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_explicit_size                                     |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_infer_size                                        |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_infer_size_trailing_empty_rows                    |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_aliases_values                                    |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_rejects_dtype_mismatch                            |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_roundtrip_to_csr                                  |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm                                                           |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce                                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_dense_noncontiguous                                       |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_dense_sparse                                      |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_shape_mismatch                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_non_csr                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_unknown_reduce                             |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_dispatch_reaches_gems_impl                                          |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_cpu_inputs_fall_back_without_recursing                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_requires_grad_rejected                                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_reduce_against_aten_cpu                                             |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_mm.py              | test_sparse_semi_structured_mm                                           |      1 |       0 |        1 |
| tests/test_special_bessel_j0.py                      | test_special_bessel_j0                                                   |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_large                                               |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_small_positive                                      |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_negative                                            |      1 |       0 |        1 |
| tests/test_special_digamma.py                        | test_special_digamma_mid                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln                                                     |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_out                                                 |      1 |       0 |        1 |
| tests/test_special_gammaln.py                        | test_special_gammaln_edge_cases                                          |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py          | test_special_legendre_polynomial_p                                       |      1 |       0 |        1 |
| tests/test_special_legendre_polynomial_p.py          | test_special_legendre_polynomial_p_various_n                             |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py             | test_special_modified_bessel_k0                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_k0.py             | test_special_modified_bessel_k0_out                                      |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t                              |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_t.py | test_special_shifted_chebyshev_polynomial_t_scalar_n                     |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward                                            |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_edge                                       |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_non_contiguous                             |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_scalar                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py_backward.py               | test_special_xlog1py_backward_needs_input_grad                           |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt                                                                |      1 |       0 |        1 |
| tests/test_sqrt.py                                   | test_sqrt_                                                               |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma                                                      |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_statistics                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_randomness                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_tiny_alpha                                           |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_reproducible                               |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_non_floating                                 |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_rejects_float64                                      |      1 |       0 |        1 |
| tests/test_standard_gamma.py                         | test_standard_gamma_generator_advances_state                             |      1 |       0 |        1 |
| tests/test_sum_to_size.py                            | test_sum_to_size                                                         |      1 |       0 |        1 |
| tests/test_sum_to_size.py                            | test_sum_to_size_extreme                                                 |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy                                                     |      1 |       0 |        1 |
| tests/test_t_copy.py                                 | test_accuracy_t_copy_out                                                 |      1 |       0 |        1 |
| tests/test_threshold.py                              | test_threshold                                                           |      1 |       0 |        1 |
| tests/test_threshold.py                              | test_threshold_backward                                                  |      1 |       0 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_w8a16_fp8                                                      |      1 |       0 |        1 |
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
| tests/test_true_divide.py                            | test_true_divide                                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_                                                        |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_out                                                     |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_scalar                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_scalar_                                          |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_scalar_tensor                                           |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_dispatch                                         |      1 |       0 |        1 |
| tests/test_true_divide.py                            | test_true_divide_tensor_inplace_dispatch                                 |      1 |       0 |        1 |
| tests/test_unfold_copy.py                            | test_unfold_copy                                                         |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index                                                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_with_none_and_tensor                                   |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_bad_index_dtype                                  |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_non_broadcastable_indices                        |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_empty_indices                                    |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_error_too_many_indices                                 |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_non_contiguous_input                                   |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_non_contiguous_input_with_none                         |      1 |       0 |        1 |
| tests/test_unsafe_index.py                           | test_unsafe_index_zero_dim_index_negative                                |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d.py                    | test_upsample_bilinear2d                                                 |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_with_scale                              |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_half_scale                              |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_empty                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_uint8                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_invalid_size                            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward                                   |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d_backward.py      | test_upsample_nearest_exact2d_backward_with_scales                       |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args                              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_indices              |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_invalid_metadata             |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_empty_nonunit_stride         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_batch_compressed_stride |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_nonempty_plain_stride        |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_dispatch                     |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_compressed_axis         |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_metadata           |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_zero_axis_invalid_indices    |      1 |       0 |        1 |
| tests/test_validate_sparse_compressed_tensor_args.py | test_validate_sparse_compressed_tensor_args_large_batch                  |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var                                                        |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var_dim                                                    |      1 |       0 |        1 |
| tests/test_var.py                                    | test_accuracy_var_correction                                             |      1 |       0 |        1 |
| tests/test_vstack.py                                 | test_accuracy_vstack                                                     |      1 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                 | test_wrapped_linear_prepack                                              |      1 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                 | test_wrapped_linear_prepack_rounds_ties_to_even_and_clamps               |      1 |       0 |        1 |
| tests/test_wrapped_linear_prepack.py                 | test_wrapped_linear_prepack_rejects_invalid_shapes                       |      1 |       0 |        1 |
| tests/test_ravel.py                                  | test_ravel_strided_offset_lazy_bits                                      |      0 |       1 |        1 |
| tests/test_ravel.py                                  | test_ravel_bfloat16_lazy_neg_copy                                        |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_layout_and_crop                             |      0 |       1 |        1 |
| tests/test_reflection_pad3d.py                       | test_reflection_pad3d_ascend_writes_out                                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_flash_attention_ascend_dispatch                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_ascend_d256_gradients                  |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention.py           | test_scaled_dot_product_attention_ascend_d256_cached_gradients           |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2                                                |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_tensor_wise                                    |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_out_dtype_default                              |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_use_fast_accum                                 |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_rejects_bias                                   |      0 |       1 |        1 |
| tests/test_scaled_grouped_mm_v2.py                   | test_scaled_grouped_mm_v2_matches_native                                 |      0 |       1 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_input_device_guard                                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_covers_every_primitive_the_ops_call                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_required_tle_keywords_exist_in_this_build                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_reports_only_absent_names                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_accepts_var_keyword                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unreadable_signature_defers                        |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_missing_keywords_unwraps_triton_builtins                            |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_honours_the_environment_opt_out                               |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_disabled_spellings                                              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_env_not_disabled_by_other_values                                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_reports_a_reason_when_unavailable                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_probe_handles_runtime_error_from_tle_getattr                        |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_is_recognised_by_module_and_name                      |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_unrelated_errors_are_not_compile_errors                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_compile_error_recognised_through_a_subclass                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_distinguishes_the_deepest_frame                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_raised_inside_triton_ignores_unrelated_exception_types              |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_degrades_on_compile_error_and_memoizes                         |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_propagates_a_real_bug                                          |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_strict_mode_raises_instead_of_degrading                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_call_passes_arguments_through_and_returns_the_fast_result           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_helpers_agree_with_each_other                                  |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_is_a_power_of_two_within_bounds                           |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_never_returns_zero_for_an_overwide_row                    |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_tile_rows_shrinks_as_live_tiles_grow                                |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_matches_triton_above_zero                                 |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_next_pow2_documented_difference_at_zero                             |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates                                                   |      0 |       1 |        1 |
| tests/test_tensorview_ascend.py                      | test_has_no_duplicates_on_an_empty_index                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_w8a16_fp8_grouped_scale_nvidia                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_w8a16_fp8_row_scale                                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_edges                                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_all_encodings                                              |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_empty                                                      |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_strides_graph_and_ties                                     |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_validation                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_partition_tails                                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_single_group_scales                                        |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_ascend                                                     |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_edges_ascend                                               |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_maximum_row_ascend                                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_all_finite_encodings_ascend                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_graph_replay_changed_inputs_ascend                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend                    |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_unaligned_storage_and_current_stream_ascend                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_large_k_ascend                                             |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_over_sort_capacity_ascend                                  |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                         | test_topk_fp8_output_dtype_and_strides_ascend                            |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_wide_window                             |      0 |       1 |        1 |
| tests/test_upsample_nearest1d_backward.py            | test_upsample_nearest1d_backward_scale_gap                               |      0 |       1 |        1 |
| TOTAL                                                |                                                                          |    290 |      63 |      353 |
