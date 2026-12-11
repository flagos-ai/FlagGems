|                         filepath                          |                                 function                                 | passed | failed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                       | test_default_candidate_is_the_current_public_export                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_reference_candidate_does_not_lookup_the_public_export               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_missing_reference_is_explicit_before_any_candidate_lookup           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_omitted_reference_and_nested_mode_restoration                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_real_hooks_ref_mode_full_grid_and_call_report                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_real_hooks_default_and_external_overrides                           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_missing_declaration_fails_only_when_enabled_and_selected            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_missing_or_unused_contract_cannot_pass                              |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_fixture_calls_do_not_replace_body                                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_fixture_contract_errors_are_failed_in_json                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_valid_reference_capability_skip_is_not_validation                   |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_actual_benchmark_methods_require_reference_invocation               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                       | test_options_are_validated_only_when_enabled                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_stable_state_skips_mode_resolution_and_device_changes_recheck       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_expired_auto_failure_invalidates_dispatch_even_after_idle           |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_environment_changes_recheck_and_removal_restores_state              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_changed_mode_clears_compiled_entries                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_failed_resolution_is_not_cached                                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_api_include_state_and_registry_changes_invalidate                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_live_mode_switches_preserve_default_cost_and_expanded               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_invalid_live_setting_raises_until_fixed                             |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_explicit_default_ignores_irrelevant_model_and_include_changes       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_model_source_is_not_a_mode_selection_dependency                     |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py               | test_auto_fuse_invalidates_all_entries_for_the_same_model                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                             | test_status_uses_stderr_and_flush                                        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                             | test_exception_chain_redacts_url_secrets                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                             | test_status_closed_stream_does_not_fail                                  |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                           | test_addmm_activation                                                    |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                           | test_addmm_activation_out                                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual                                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_alias                                           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_level                                           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_non_float_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_no_active_level                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_shape_mismatch                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_double_dual_rejected                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_requires_grad_primal                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_reentry_guard_requires_inference_mode           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_inference_mode                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                  | test_accuracy__make_dual_registration_wiring                             |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                     | test_sobol_engine_scramble_                                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward                                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_shapes                                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_dim_forms                                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_dim_forms_large                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_zero_nnz_and_zero_axis                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_stored_offsets                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_out                                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_uncoalesced_self                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_duplicate_coordinates                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_special_values                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_copy_special_values                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_regather_rejects_non_float_dtypes              |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_negative_dense_self                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_negative_out_of_range_dim                      |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_negative_aliased_dim                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                        | test_sparse_sum_backward_dispatch                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos                                                                |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_special_values                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                        | test_acos_backward_fused_kernel_count                                    |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                         | test_adaptive_max_pool1d_accuracy                                        |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                         | test_adaptive_max_pool1d_list_output_size                                |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                         | test_adaptive_max_pool1d_edge_cases                                      |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                | test_add_rms_norm                                                        |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                      | test_addmm_                                                              |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_preserves_forward_view_semantics                     |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                       | test_alias_backward_single_kernel                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_accuracy_aminmax_no_dim                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test__aminmax                                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test__aminmax_zero                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test__aminmax_inf                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test__aminmax_int                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test__aminmax_scalar                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test__aminmax_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_underscore_aminmax_nan                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_underscore_aminmax_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_underscore_aminmax_out_resizes_and_aliases                          |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_underscore_aminmax_out_rejects_mismatch                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_underscore_aminmax_empty_matches_aten                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_coordinate_view                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_no_dim_strided                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward_ties                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward_zero_ties_in_tail                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward_selective_gradient                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward_registered_dispatch                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward_noncontiguous_and_nan                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                     | test_aminmax_backward_single_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                      | test_arange                                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2                                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2__integer_rejects                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_special_values                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_broadcast                                                   |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_range                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_integer                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_all_integer                                                 |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_boundary_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2_zero_size                                                   |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2__range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                     | test_arctan2__noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_default_storage_offset                     |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_resizes                                |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_aliases_input                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                  |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_float8_byte_path                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                             | test_accuracy_as_strided_copy_out_float8_byte_path                       |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward_singular                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_backward_real_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_backward_uses_gems_compute                                          |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                              | test_atan2_backward_bf16_broadcast_rounding                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_complex                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_one_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_two_dim_identity                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_high_rank_identity                              |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_alias_semantics                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dtype_neutrality                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_zero_sized                                      |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                  | test_accuracy_atleast_2d_dispatch_stability                              |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                    | test_baddbmm_                                                            |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py         | test_batch_norm_gather_stats_with_counts                                 |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount                                                   |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount_with_weights                                      |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount_with_minlength                                    |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount_empty                                             |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount_single                                            |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount_all_zeros                                         |      1 |      0 |       0 |        1 |
| tests/test_bincount.py                                    | test_accuracy_bincount_weights_edge_cases                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                           | test_bitwise_or_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_or_scalar.py                           | test_bitwise_or_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                             | test_blackman_window                                                     |      1 |      0 |       0 |        1 |
| tests/test_blackman_window.py                             | test_blackman_window_periodic                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte_strided                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte_fractional                                                |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte_requires_grad                                             |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte_complex                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte_integer_limits                                            |      1 |      0 |       0 |        1 |
| tests/test_cast_Byte.py                                   | test_cast_Byte_negative_view                                             |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat                                                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_empty_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_out_matches_reference                                           |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_single_input_is_a_copy                                          |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_multi_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_fake_tensor_never_reads_storage                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_export_uses_custom_op                                           |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_compile_forward_and_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_out_fake_meta_and_functionalize                                 |      1 |      0 |       0 |        1 |
| tests/test_cat.py                                         | test_cat_meta_tensor                                                     |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                        | test_ceil                                                                |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                        | test_ceil_                                                               |      1 |      0 |       0 |        1 |
| tests/test_ceil.py                                        | test_ceil_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                            | test_cholesky_inverse                                                    |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                            | test_cholesky_inverse_upper                                              |      1 |      0 |       0 |        1 |
| tests/test_cholesky_inverse.py                            | test_cholesky_inverse_batch                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max                                                           |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_                                                          |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_low_precision                                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_uint8_int_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_int8_overflow_scalar                                      |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_uint8_overflow_scalar                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_uint8_boundary_scalar                                     |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max__value_ranges                                             |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_params                                                    |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max__params                                                   |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_clamp_max.py                                   | test_clamp_max__broadcast                                                |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce                                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_large_key_space                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_coalesced_input                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_value_ranges                                               |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_nan_inf                                                    |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_dense_input                                        |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_csr_input                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test_coalesce_rejects_fp8_input                                          |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce                                                           |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_value_ranges                                              |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_nan_inf                                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_dense_dims                                                |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out_dense_dims                                            |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_coalesced_input                                   |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_out_rejects_wrong_dtype_and_shape                         |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_dense_input                                       |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_csr_input                                         |      1 |      0 |       0 |        1 |
| tests/test_coalesce.py                                    | test__coalesce_rejects_fp8_input                                         |      1 |      0 |       0 |        1 |
| tests/test_concat_and_cache_mla.py                        | test_concat_and_cache_mla                                                |      1 |      0 |       0 |        1 |
| tests/test_contiguous.py                                  | test_accuracy_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc_backward.py                           | test_conv_tbc_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_layout                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_empty_batch                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_empty_channel                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_invalid                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_deterministic                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_out                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_large_reduction                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_fp64_precision                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_64bit_address                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_out_strided                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_out_input_alias                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_invalid_tensors                                |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_spatial_boundaries                             |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_repeated_input_alias                           |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_channel_tiles                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_large_dilation                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution_backward.py                        | test_convolution_backward_fresh_buffers                                  |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                      | test_copy_sparse_to_sparse_                                              |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                      | test_copy_sparse_to_sparse_self_alias                                    |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                      | test_copy_sparse_to_sparse_dtype_conversion                              |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                      | test_copy_sparse_to_sparse_nonempty_shrink_raises                        |      1 |      0 |       0 |        1 |
| tests/test_copy_sparse_to_sparse_.py                      | test_copy_sparse_to_sparse_nonempty_grow                                 |      1 |      0 |       0 |        1 |
| tests/test_cosine_embedding_loss.py                       | test_cosine_embedding_loss                                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_1d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_1d_dilation                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_2d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_large_kernel                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_2d_dilation                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_2d_asymmetric                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_3d                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_3d_dilation                                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_1d_asymmetric                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_3d_asymmetric                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_channel_counts_2d                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_channel_counts_1d_3d                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_pointwise_escape                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_scalar_params                                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_output_shape                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_output_shape_grid                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_non_contiguous_input                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_non_contiguous_weight                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_interface                                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_edge_cases                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_convolution.py                           | test_cudnn_convolution_invalid_ndim                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_accuracy                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_accuracy_no_bias                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_projection                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_dropout_training                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_dropout_state                                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_dropout_eval                                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_dropout_applied                                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_cy_shape                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_lstm_no_cx                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_weight_buf                                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_packed                                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_packed_bidirectional                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_dispatch                                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_rnn.py                                   | test_cudnn_rnn_deterministic                                             |      1 |      0 |       0 |        1 |
| tests/test_cumsum_.py                                     | test_cumsum_                                                             |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy                                                |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_empty                                          |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_empty_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_zero_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_single_element                                 |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_autograd_contract                              |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_neg_view                                       |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_neg_view_complex                               |      1 |      0 |       0 |        1 |
| tests/test_detach_copy.py                                 | test_accuracy_detach_copy_complex_layouts                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_int                                                   |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_low_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_single_element                                        |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_value_ranges                                          |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_params                                                |      1 |      0 |       0 |        1 |
| tests/test_diagonal_copy.py                               | test_diagonal_copy_broadcast                                             |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_coo                                                   |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_matches_indices_formula                               |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_unsupported_layouts_raise                             |      1 |      0 |       0 |        1 |
| tests/test_dimV.py                                        | test_accuracy_dimV_dispatch_stability                                    |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward_functional                                             |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward_non_contiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_dot_backward.py                                | test_dot_backward_use_gems_entry                                         |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_portable_abi                             |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_preserves_nibble_bytes_and_segment_order |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_noncontiguous_inputs                     |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_zero_out_features                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_rejects_invalid_contract                 |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_pack_4bit_weight.py                  | test_dyn_quant_pack_4bit_weight_rejects_device_mismatch                  |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py                | test_embedding_bag_dense_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py                | test_embedding_bag_dense_backward_with_weights                           |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_dense_backward.py                | test_embedding_bag_dense_backward_mode_sum                               |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized                                              |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_memory_format                                |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_device_default_cpu                           |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_out_matches_reference                        |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_requires_quantized_dtype                     |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_rejects_string_memory_format                 |      1 |      0 |       0 |        1 |
| tests/test_empty_affine_quantized.py                      | test_empty_affine_quantized_registered_in_full_config                    |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv                                                              |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_                                                             |      1 |      0 |       0 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv_low_precision                                                |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                         | test_eye                                                                 |      1 |      0 |       0 |        1 |
| tests/test_eye.py                                         | test_eye_m                                                               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine                            |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_tensor_qparams             |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_half_to_even               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_noncontiguous              |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_accuracy_fake_quantize_per_tensor_affine_empty                      |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_tensor_affine.py             | test_fake_quantize_per_tensor_affine_invalid_qparams                     |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift                                                       |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift_int_dim                                               |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_fft_ifftshift.py                               | test_fft_ifftshift_scalar                                                |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test__flash_attention_forward                                            |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_sparse_attention                                                    |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_forward_gqa_alibi_softcap                           |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_foward_splitkv                                      |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_foward_swa                                          |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_flash_fwd_dropout                                                   |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_splitkv_combine_output_layout                                       |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_splitkv_combine_graph_replay                                        |      1 |      0 |       0 |        1 |
| tests/test_flash_attention.py                             | test_splitkv_mha_output_layout                                           |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                | test_float_power_                                                        |      1 |      0 |       0 |        1 |
| tests/test_float_power_.py                                | test_float_power_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_tensor_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_single_input_gradient                                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_backward_grad_fn                                               |      1 |      0 |       0 |        1 |
| tests/test_fmod_backward.py                               | test_fmod_scalar_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full                                                                |      1 |      0 |       0 |        1 |
| tests/test_full.py                                        | test_full_float64_preserves_scalar_bits                                  |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_q_path                                                              |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_kv_path                                                             |      1 |      0 |       0 |        1 |
| tests/test_fused_deepseek_v4_qnorm_rope_kv_rope_insert.py | test_combined                                                            |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                      | test_gather                                                              |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                      | test_gather_strided_index                                                |      1 |      0 |       0 |        1 |
| tests/test_gather.py                                      | test_gather_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu                                                                |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_gelu.py                                        | test_gelu_                                                               |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_array                                                      |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalarint                                                  |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalararray                                                |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_scalarrayint                                               |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_tensorarray                                                |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_tensorarrayint_promotion                                   |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_output_order_and_negative_dim                              |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_int_promotion                                              |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_quadratic_exactness                                        |      1 |      0 |       0 |        1 |
| tests/test_gradient.py                                    | test_gradient_error_paths                                                |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d                                                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d_varied_output_sizes                                 |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_3d.py                             | test_grid_sampler_3d_explicit_autograd_rejection                         |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell                                                   |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_zero_sized                                        |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_invalid_input                                     |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_complex_rejected                                  |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_autograd_graph                                    |      1 |      0 |       0 |        1 |
| tests/test_gru_cell.py                                    | test_accuracy_gru_cell_keyword_arguments                                 |      1 |      0 |       0 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward_grad_input                                      |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type                           |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_dense_family              |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_sparse_family             |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_opaque                    |      1 |      0 |       0 |        1 |
| tests/test_has_compatible_shallow_copy_type.py            | test_accuracy_has_compatible_shallow_copy_type_cross_family              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                 | test_histogramdd_basic                                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                 | test_histogramdd_with_range                                              |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                 | test_histogramdd_density                                                 |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                 | test_histogramdd_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_histogramdd.py                                 | test_histogramdd_degenerate_range                                        |      1 |      0 |       0 |        1 |
| tests/test_hypot_.py                                      | test_hypot_                                                              |      1 |      0 |       0 |        1 |
| tests/test_igammac_backward.py                            | test_igammac_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put_acc_false                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put_acc_true                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__acc_false                                                |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__acc_true                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put_error_all_none                                            |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__error_all_none                                           |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put_mixed_none_and_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__large_n_grid                                             |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__generated_grid_is_capped_and_stride_covers_all_tiles     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__large_strided_offset                                     |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__bf16_strided_boundary                                    |      1 |      0 |       0 |        1 |
| tests/test_index_put.py                                   | test_index_put__single_element_index                                     |      1 |      0 |       0 |        1 |
| tests/test_infinitely_differentiable_gelu_backward.py     | test_infinitely_differentiable_gelu_backward                             |      1 |      0 |       0 |        1 |
| tests/test_ior_tensor.py                                  | test_ior_tensor                                                          |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                        | test_accuracy_isin                                                       |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                        | test_accuracy_isin_scalar_tensor                                         |      1 |      0 |       0 |        1 |
| tests/test_isin.py                                        | test_accuracy_isin_tensor_scalar                                         |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py              | test_jagged_to_padded_dense_forward                                      |      1 |      0 |       0 |        1 |
| tests/test_jagged_to_padded_dense_forward.py              | test_jagged_to_padded_dense_forward_padding                              |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                         | test_lcm                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lcm.py                                         | test_lcm_low_precision                                                   |      1 |      0 |       0 |        1 |
| tests/test_less.py                                        | test_less                                                                |      1 |      0 |       0 |        1 |
| tests/test_less.py                                        | test_less_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                             | test_accuracy_lift_fresh_copy                                            |      1 |      0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                             | test_accuracy_lift_fresh_copy_low_precision                              |      1 |      0 |       0 |        1 |
| tests/test_lift_fresh_copy.py                             | test_accuracy_lift_fresh_copy_empty                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_2x2_kernel                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_jacobi                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_complex                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_2x2_kernel                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_jacobi                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_trivial                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_trivial                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_2x2_low_precision                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_trivial_complex                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_batch_complex                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_uplo_upper                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_uplo_upper_complex                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_jacobi_global                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_complex_global                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_ascending_order                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_nonsquare_raises                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors_2x2                               |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors_global                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_underlying_linalg_eigh_no_vectors_complex_global                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_gradients                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_matches_closed_form_exactly                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_tiled_path_matches_fused                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_closed_form                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_eigenvalue_only                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_batched                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_uplo                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_uses_autograd_function                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_requires_grad_mode                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_complex_not_implemented                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_compute_v_false                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_trivial                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_non_contiguous_grad                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_expanded_grad                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_eigh.py                                 | test_linalg_eigh_backward_repeated_eigenvalues_non_finite                |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor_ex.py                        | test_linalg_ldl_factor_ex                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_lu_only                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_b_only                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_noncontiguous                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_forward_unchanged                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve_backward.py                    | test_linalg_lu_solve_backward_flags                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_vector_1d                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_vector_nd                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_matrix_2d                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_matrix_2d_svd                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_matrix_batch                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_keepdim_dtype                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_bad_dim_length_rejected                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_ord_without_dim_requires_1d_2d                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_unsupported_matrix_ord_rejected                                     |      1 |      0 |       0 |        1 |
| tests/test_linalg_norm.py                                 | test_fro_on_1d_rejected                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_linalg_svd_full_matrices                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_linalg_svd_reduced                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_linalg_svd_batched                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_linalg_svd_orthonormal                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_full_matrices                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_reduced                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_compute_uv_false                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_orthonormal                                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_driver                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test__linalg_svd_driver_checked_before_dtype                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward_matches_native                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward_s_only                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward_none_grads                             |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward_repeated_values_nan                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_svd.py                                  | test_accuracy_linalg_svd_backward_forward_unchanged                      |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | test_linspace                                                            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_dtype_and_endpoints                        |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_cpu_allocation_options                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_default_and_meta_device                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_invalid_zero_endpoints                     |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_existing_step_rejection                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_no_fill_launch_and_fresh_output            |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_meta_endpoints                             |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_meta_endpoint_rank_validation              |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_meta_allocation_options                    |      1 |      0 |       0 |        1 |
| tests/test_linspace.py                                    | TestGenericLinspaceEmpty.test_meta_sparse_layout_rejected                |      1 |      0 |       0 |        1 |
| tests/test_log_sigmoid.py                                 | test_log_sigmoid                                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                 | test_logical_and                                                         |      1 |      0 |       0 |        1 |
| tests/test_logical_and.py                                 | test_logical_and_                                                        |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward                                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_logsumexp_backward_matches_aten_composite                           |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward_large_and_neg_inf                       |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward_non_contiguous                          |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp_backward_empty_reduction                         |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_logsumexp_backward_no_grad_input                                    |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_accuracy_logsumexp                                                  |      1 |      0 |       0 |        1 |
| tests/test_logsumexp.py                                   | test_logsumexp_backward_high_rank_and_duplicate_dims                     |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info                                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_singular                                               |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_singular_positions                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_info_shape                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_info_ignores_nonfinite_pivots                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_info_reports_nan_only_as_nonzero_when_zero_absent                |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_empty_batch_dimensions                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_with_info.py                                | test_lu_with_info_exact_zero_pivot_position                              |      1 |      0 |       0 |        1 |
| tests/test_masked_scale.py                                | test_masked_scale                                                        |      1 |      0 |       0 |        1 |
| tests/test_matmul_bias_activation.py                      | test_matmul_bias_activation                                              |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d_with_indices.py                     | test_max_pool1d_with_indices                                             |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean                                                                |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_empty_explicit_dtype                                           |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_empty_rejects_non_floating_input                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_empty_rejects_non_floating_dtype                               |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_dim                                                            |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_dim_empty                                                      |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_dim_empty_explicit_dtype                                       |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_dim_large_k                                                    |      1 |      0 |       0 |        1 |
| tests/test_mean.py                                        | test_mean_dim_large_innerdim                                             |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                     | test_mhc_post_vs_ref                                                     |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                     | test_mhc_split_sinkhorn                                                  |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                     | test_mhc_pre_vs_ref                                                      |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                     | test_mhc_bwd_vs_ref                                                      |      1 |      0 |       0 |        1 |
| tests/test_mhc_ops.py                                     | test_hc_head_fused_kernel_vs_ref                                         |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                            | test_mkldnn_rnn_layer                                                    |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                            | test_mkldnn_rnn_layer_direct_wrapper                                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_rnn_layer.py                            | test_mkldnn_rnn_layer_direct_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_mse_loss.py                                    | test_mse_loss                                                            |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_with_replacement                                        |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_with_replacement_1                                      |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_does_not_mutate_input                                   |      1 |      0 |       0 |        1 |
| tests/test_multinomial.py                                 | test_multinomial_without_replacement                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean                                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_dim                                                         |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_multi_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_dim_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_edge                                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_empty_and_dtype                                             |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_zero_sized_free_dimensions                                  |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_real_input_complex_output                                   |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_dtype_downcast                                              |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_invalid_dims                                                |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_out_resizes_and_returns_out                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_out_dtype_downcast                                          |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_out_rejects_explicit_dtype_mismatch                         |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_out_rejects_device_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_complex_input                                               |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_complex_and_autograd                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_backward_all_nan_slice                                      |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_out_rejects_autograd                                        |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_complex_input_real_dtype                                    |      1 |      0 |       0 |        1 |
| tests/test_nanmean.py                                     | test_nanmean_backward_dim                                                |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_nondefault_stream                                                   |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_batch_norm_small_reduction_precision                                |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_fused_batchnorm_more_seeds                                          |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_native_batch_norm_backward_single_sample                            |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_native_batch_norm_backward_preserves_eval_statistics                |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_native_batch_norm_backward_saved_statistics_follow_native_dispatch  |      1 |      0 |       0 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_empty_spatial_native_cuda_contract                                  |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                          | test_ne                                                                  |      1 |      0 |       0 |        1 |
| tests/test_ne.py                                          | test_ne_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                          | test_nested_from_padded                                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                          | test_nested_from_padded_fuse_transform_0213                              |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                          | test_nested_from_padded_int_dtypes                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                          | test_nested_from_padded_non_contiguous_input                             |      1 |      0 |       0 |        1 |
| tests/test_nested_from_padded.py                          | test_nested_from_padded_all_padding                                      |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py            | test_nested_tensor_softmax_with_shape                                    |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_softmax_with_shape.py            | test_nested_tensor_softmax_with_shape_full_length                        |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                | test_nested_view_from_jagged_copy_2d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                | test_nested_view_from_jagged_copy_1d                                     |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                | test_nested_view_from_jagged_copy_lengths                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged_copy.py                | test_nested_view_from_jagged_copy_min_seqlen                             |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_backward                                                            |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_dispatch_and_compute                                                |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_saved_hooks_and_fresh_data                                          |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d_backward.py                         | test_nondefault_stream                                                   |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                             | test_model_loaded_once_per_version                                       |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                             | test_proposer_cache_separates_outer_package_versions                     |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                           | test_beam_search_score                                                   |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                           | test_beam_search_score_                                                  |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm                                             |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm_with_alpha                                  |      0 |      0 |       1 |        1 |
| tests/test_cslt_sparse_mm.py                              | test_accuracy_cslt_sparse_mm_transpose                                   |      0 |      0 |       1 |        1 |
| tests/test_erfinv_.py                                     | test_erfinv__fp8                                                         |      0 |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_hygon_fp32_flash_attention_forward                                  |      0 |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_hygon_fp32_flash_attention_negative_logit_sentinel                  |      0 |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_flash_attention_foward_nonsquare_qk                                 |      0 |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_ascend_varlen_forward_backward_padded_heads                         |      0 |      0 |       1 |        1 |
| tests/test_flash_attention.py                             | test_ascend_dense_forward_backward                                       |      0 |      0 |       1 |        1 |
| tests/test_fp8_einsum.py                                  | test_accuracy_fp8_einsum                                                 |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_ascend_config                                                  |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_tile_boundaries                                                |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_finite_edge_accuracy                                           |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_layout_and_storage                                             |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_public_api_accuracy                                            |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_forward_backward_against_autograd                              |      0 |      0 |       1 |        1 |
| tests/test_gelu.py                                        | test_gelu_more_than_65535_tiles                                          |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward                                                 |      0 |      0 |       1 |        1 |
| tests/test_hardshrink_backward.py                         | test_hardshrink_backward_special_values                                  |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                     | test_max_pool1d_with_indices_special_values                              |      0 |      0 |       1 |        1 |
| tests/test_max_pool1d_with_indices.py                     | test_max_pool1d_with_indices_bit_patterns                                |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                        | test_mean_dim_reduce_all                                                 |      0 |      0 |       1 |        1 |
| tests/test_mean.py                                        | test_mean_dim_none_keepdim                                               |      0 |      0 |       1 |        1 |
| tests/test_mhc_ops.py                                     | test_hc_head_fused_kernel_vs_vllm                                        |      0 |      0 |       1 |        1 |
| tests/test_native_batch_norm_backward.py                  | test_dispatch_and_compute                                                |      0 |      1 |       0 |        1 |
| TOTAL                                                     |                                                                          |    588 |      1 |      28 |      617 |
|                         filepath                          |                                 function                                 | passed | skipped | SUBTOTAL |
| --------------------------------------------------------- | ------------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nonzero.py                                     | test_nonzero                                                             |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum                                                       |      1 |       0 |        1 |
| tests/test_normed_cumsum.py                               | test_normed_cumsum_output_is_normalized                                  |      1 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like                                                           |      1 |       0 |        1 |
| tests/test_ones_like.py                                   | test_ones_like_empty                                                     |      1 |       0 |        1 |
| tests/test_pad.py                                         | test_pad                                                                 |      1 |       0 |        1 |
| tests/test_patch_util.py                                  | test_vllm_extension_legacy_and_stable_abi_fallback                       |      1 |       0 |        1 |
| tests/test_pixel_shuffle.py                               | test_pixel_shuffle                                                       |      1 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma                                                           |      1 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma_wide_domain                                               |      1 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma_out                                                       |      1 |       0 |        1 |
| tests/test_polygamma.py                                   | test_polygamma_                                                          |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_backward                                                            |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_dispatch_and_compute                                                |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_saved_hooks_and_fresh_data                                          |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_nondefault_stream                                                   |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_product_single_zero_against_float64_derivative                      |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_split_product_with_and_without_zeros                                |      1 |       0 |        1 |
| tests/test_prod_backward.py                               | test_product_zeros_and_nonfinite_values                                  |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                              | test_accuracy_quantized_lstm                                             |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                              | test_accuracy_quantized_lstm_bidirectional                               |      1 |       0 |        1 |
| tests/test_quantized_lstm.py                              | test_accuracy_quantized_lstm_no_bias                                     |      1 |       0 |        1 |
| tests/test_randint_like.py                                | test_randint_like                                                        |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal_dispatch_and_autograd                                    |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal                                                          |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal_                                                         |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal_backward                                                 |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal_backward_functional                                      |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal_backward_noncontiguous                                   |      1 |       0 |        1 |
| tests/test_reciprocal.py                                  | test_reciprocal_backward_single_kernel                                   |      1 |       0 |        1 |
| tests/test_relu.py                                        | test_relu                                                                |      1 |       0 |        1 |
| tests/test_relu.py                                        | test_relu_                                                               |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                           | test_repeat_interleave_self_int                                          |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                           | test_repeat_interleave_self_int_non_contiguous                           |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                           | test_repeat_interleave_tensor                                            |      1 |       0 |        1 |
| tests/test_repeat_interleave.py                           | test_repeat_interleave_self_tensor                                       |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as                                                          |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_view_strided                                             |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_materialized_copy                                        |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_special                                                  |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_backward                                                 |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_other_has_no_gradient                                    |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_complex_copy                                             |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_dispatch                                                 |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_tile_kernel                                              |      1 |       0 |        1 |
| tests/test_reshape_as.py                                  | test_reshape_as_tile_plan_rejects_inexpressible                          |      1 |       0 |        1 |
| tests/test_resolve_neg.py                                 | test_accuracy_resolve_neg                                                |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_single_dim                                                     |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_multi_dims                                                     |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_flatten                                                        |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_with_non_dense_input                                           |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_backward                                                       |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_backward_registered_dispatch                                   |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_backward_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_roll.py                                        | test_roll_backward_single_kernel                                         |      1 |       0 |        1 |
| tests/test_rrelu_.py                                      | test_rrelu_                                                              |      1 |       0 |        1 |
| tests/test_rrelu_.py                                      | test_rrelu__custom_bounds                                                |      1 |       0 |        1 |
| tests/test_rrelu_.py                                      | test_rrelu__inplace                                                      |      1 |       0 |        1 |
| tests/test_rrelu_.py                                      | test_rrelu__training                                                     |      1 |       0 |        1 |
| tests/test_rrelu_.py                                      | test_rrelu__non_contiguous                                               |      1 |       0 |        1 |
| tests/test_rwkv_mm_sparsity.py                            | test_rwkv_mmsparsity                                                     |      1 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py      | test_scaled_dot_product_efficient_attention                              |      1 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py      | test_scaled_dot_product_efficient_attention_causal                       |      1 |       0 |        1 |
| tests/test_scaled_dot_product_efficient_attention.py      | test_scaled_dot_product_efficient_attention_logsumexp                    |      1 |       0 |        1 |
| tests/test_scatter_reduce.py                              | test_scatter_reduce_add                                                  |      1 |       0 |        1 |
| tests/test_scatter_reduce.py                              | test_scatter_reduce_multiply                                             |      1 |       0 |        1 |
| tests/test_scatter_reduce.py                              | test_scatter_reduce_add_                                                 |      1 |       0 |        1 |
| tests/test_scatter_reduce.py                              | test_scatter_reduce_multiply_                                            |      1 |       0 |        1 |
| tests/test_set_.py                                        | test_set_source_tensor                                                   |      1 |       0 |        1 |
| tests/test_set_.py                                        | test_set_source_tensor_storage_offset                                    |      1 |       0 |        1 |
| tests/test_set_.py                                        | test_set_default                                                         |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu                                                                |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_                                                               |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_backward                                                       |      1 |       0 |        1 |
| tests/test_slice_scatter.py                               | test_slice_scatter                                                       |      1 |       0 |        1 |
| tests/test_slice_scatter.py                               | testslice_scatter_with_self_overlapping_input                            |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d                                               |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_bias                                          |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_strided_bias                                  |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_output_padding_dilation                       |      1 |       0 |        1 |
| tests/test_slow_conv_transpose3d.py                       | test_slow_conv_transpose3d_scalar_stride                                 |      1 |       0 |        1 |
| tests/test_softplus.py                                    | test_softplus                                                            |      1 |       0 |        1 |
| tests/test_softplus.py                                    | test_softplus_backward                                                   |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to.py                         | test_sparse_broadcast_to_identity                                        |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to.py                         | test_sparse_broadcast_to_prepend                                         |      1 |       0 |        1 |
| tests/test_sparse_broadcast_to.py                         | test_sparse_broadcast_to_expand_sparse_dim                               |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py          | test_sparse_compressed_tensor_with_dims                                  |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py          | test_sparse_compressed_tensor_with_dims_zero_nnz                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor_with_dims.py          | test_sparse_compressed_tensor_with_dims_fill_matches_validated           |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe                                            |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe_hybrid                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe_dtype                                      |      1 |       0 |        1 |
| tests/test_sparse_csr_tensor_unsafe.py                    | test_sparse_csr_tensor_unsafe_skips_index_validation                     |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                        | test_sparse_sampled_addmm                                                |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                        | test_sparse_sampled_addmm_large                                          |      1 |       0 |        1 |
| tests/test_sparse_sampled_addmm.py                        | test_sparse_sampled_addmm_out                                            |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                             | test_special_airy_ai                                                     |      1 |       0 |        1 |
| tests/test_special_airy_ai.py                             | test_special_airy_ai_out                                                 |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py              | test_special_chebyshev_polynomial_w                                      |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py              | test_special_chebyshev_polynomial_w_out_of_domain                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_w.py              | test_special_chebyshev_polynomial_w_out                                  |      1 |       0 |        1 |
| tests/test_special_gammainc.py                            | test_special_gammainc                                                    |      1 |       0 |        1 |
| tests/test_special_gammainc.py                            | test_special_gammainc_boundary_x_zero                                    |      1 |       0 |        1 |
| tests/test_special_gammainc.py                            | test_special_gammainc_boundary_a_one                                     |      1 |       0 |        1 |
| tests/test_special_gammainc.py                            | test_special_gammainc_boundary_large_x                                   |      1 |       0 |        1 |
| tests/test_special_gammainc.py                            | test_special_gammainc_broadcast                                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_tensor_tensor_broadcast               |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_fast_degrees                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_special_x                             |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_promotion_and_nonfinite_degree        |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_large_degree_fast_exit_and_recurrence |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_is_not_differentiable                 |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_n_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_x_scalar                              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_scalar_noncontiguous_layouts          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_scalar_float64_precision              |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_out                                   |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_out_resize_and_noncontiguous          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_n_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_x_scalar_out                          |      1 |       0 |        1 |
| tests/test_special_laguerre_polynomial_l.py               | test_special_laguerre_polynomial_l_rejects_unsupported_compute_dtype     |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py                  | test_special_modified_bessel_i1                                          |      1 |       0 |        1 |
| tests/test_special_modified_bessel_i1.py                  | test_special_modified_bessel_i1_out                                      |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py           | test_special_scaled_modified_bessel_k1                                   |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py           | test_special_scaled_modified_bessel_k1_out                               |      1 |       0 |        1 |
| tests/test_special_scaled_modified_bessel_k1.py           | test_special_scaled_modified_bessel_k1_edge_cases                        |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                             | test_special_xlog1py                                                     |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                             | test_special_xlog1py_small_int                                           |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                             | test_special_xlog1py_x_zero                                              |      1 |       0 |        1 |
| tests/test_special_xlog1py.py                             | test_special_xlog1py_y_nan                                               |      1 |       0 |        1 |
| tests/test_square.py                                      | test_square                                                              |      1 |       0 |        1 |
| tests/test_square.py                                      | test_square_                                                             |      1 |       0 |        1 |
| tests/test_square.py                                      | test_square_out                                                          |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                         | test_standard_gamma_grad                                                 |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                         | test_standard_gamma_grad_near_mode                                       |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                         | test_standard_gamma_grad_away_from_mode                                  |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                         | test_standard_gamma_grad_small_output                                    |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                         | test_standard_gamma_grad_mismatched_dtype_raises                         |      1 |       0 |        1 |
| tests/test_standard_gamma_grad.py                         | test_standard_gamma_grad_integer_dtype_raises                            |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_fast_float32                                           |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_rank1_float32                                          |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_rank1_zero_basis                                       |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_gram_ill_conditioned_orthonormal                       |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_gram_zero_and_repeated_singular_values                 |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_tiny_rank_degenerate_inputs                            |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_rank2_boundary_degenerate_inputs                       |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_fallback_modes                                         |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_non_contiguous_empty_and_complex                       |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_complex64_reconstruction                               |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_low_precision_float32_route                            |      1 |       0 |        1 |
| tests/test_svd.py                                         | test_accuracy_svd_some_false_reconstruction                              |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take                                                                |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_out                                                            |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_negative_index                                                 |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_out_of_bounds                                                  |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_out_noncontiguous                                              |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_out_resizes_empty_tensor                                       |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_out_rejects_mismatched_dtype                                   |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_empty                                                          |      1 |       0 |        1 |
| tests/test_take.py                                        | test_take_multidim_index                                                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d                                                         |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_kernel_padding_stride                                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_without_bias                                            |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_default_bias                                            |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_int_kernel_and_defaults                                 |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_empty                                                   |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_noncontiguous_input                                     |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_does_not_mutate_operands                                |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_unsupported_dtype                               |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_non_tensor_weight                               |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_rank3_weight                                    |      1 |       0 |        1 |
| tests/test_thnn_conv2d.py                                 | test_thnn_conv2d_rejects_cin_mismatch                                    |      1 |       0 |        1 |
| tests/test_threshold_.py                                  | test_threshold_                                                          |      1 |       0 |        1 |
| tests/test_trace_backward.py                              | test_trace_backward                                                      |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril                                                                |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_noncontiguous                                                  |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_wide_exact_row_dispatch                                        |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_tiny_batched_tile_dispatch                                     |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_tiny_batched_tile_correctness                                  |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out                                                            |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out_resizes                                                    |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out_aliases_input                                              |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out_noncontiguous_out                                          |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out_sliced_leading_batch_out                                   |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out_extreme_diagonal_noncontiguous_out                         |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_out_strided_dispatch_guards                                    |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace                                                        |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_noncontiguous                                          |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_strided_batched_view                                   |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_expanded_view                                          |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_overlapping_as_strided_view                            |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_empty                                                          |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_empty                                                  |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_extreme_diagonal                                       |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_invalid_rank                                                   |      1 |       0 |        1 |
| tests/test_tril.py                                        | test_tril_inplace_invalid_rank                                           |      1 |       0 |        1 |
| tests/test_unbind_copy.py                                 | test_unbind_copy                                                         |      1 |       0 |        1 |
| tests/test_unbind_copy.py                                 | test_unbind_copy_default_dim                                             |      1 |       0 |        1 |
| tests/test_unique2.py                                     | test_unique2                                                             |      1 |       0 |        1 |
| tests/test_unique2.py                                     | test_unique2_empty_input                                                 |      1 |       0 |        1 |
| tests/test_unique2.py                                     | test_unique2_large_reduce                                                |      1 |       0 |        1 |
| tests/test_unique2.py                                     | test_unique2_edge_cases                                                  |      1 |       0 |        1 |
| tests/test_unique2.py                                     | test_unique2_float_special_values                                        |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_vjp                                                                 |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_registered_forward_backward                                         |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_masked_broadcast                                                    |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_index_autograd                                                      |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_fresh_gradients                                            |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_current_stream_and_hooks                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_prepared_saved_tensor_hook_layout                                   |      1 |       0 |        1 |
| tests/test_unsafe_masked_index_put_accumulate_backward.py | test_negative_indices_value_gradients                                    |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa                                               |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_uint8_and_layout                              |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_transposed_input                              |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_out                                           |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_vec                                           |      1 |       0 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_vec_requires_one_size                         |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                 | test_upsample_nearest3d_backward                                         |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                 | test_upsample_nearest3d_backward_with_scales                             |      1 |       0 |        1 |
| tests/test_upsample_nearest3d_backward.py                 | test_upsample_nearest3d_backward_grad_input                              |      1 |       0 |        1 |
| tests/test_upsample_trilinear3d_backward.py               | test_upsample_trilinear3d_backward                                       |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py          | test_value_selecting_reduction_backward                                  |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py          | test_value_selecting_reduction_backward_max_dim                          |      1 |       0 |        1 |
| tests/test_value_selecting_reduction_backward.py          | test_value_selecting_reduction_backward_min_dim                          |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_fresh_tensor                                                |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_bumps_on_inplace_ops                                        |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_inplace_under_no_grad                                       |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_views_share_base_counter                                    |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_noncontiguous_and_strided_views                             |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_dtype_sweep                                                 |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_sparse_layouts                                              |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_inference_mode_raises                                       |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_meta_tensor                                                 |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_matches_reference_table                                     |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_dispatch_sentinel_composite_key                             |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_disjoint_from_native_neighbors                              |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_non_tensor_input                                            |      1 |       0 |        1 |
| tests/test_version.py                                     | test_version_bump_sequence_matches_native                                |      1 |       0 |        1 |
| tests/test_weight_norm.py                                 | test_weight_norm                                                         |      1 |       0 |        1 |
| tests/test_xor.py                                         | test_xor                                                                 |      1 |       0 |        1 |
| tests/test_xor.py                                         | test_xor_scalar                                                          |      1 |       0 |        1 |
| tests/test_silu.py                                        | test_silu_edge_cases                                                     |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_silu_forward_backward_edge                                          |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_forward_contract                                         |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_grid_balance_shapes                                      |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_empty                                                    |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_special_values                                           |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_noncontiguous_uses_common_fallback                       |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_public_path_record                                       |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_inplace_keeps_alias                                      |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_direct_backward_stays_common                             |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_registrar_scope                                          |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_supported_contiguous_uses_single_route                   |      0 |       1 |        1 |
| tests/test_silu.py                                        | test_metax_silu_large_noncontiguous_uses_generic_fallback                |      0 |       1 |        1 |
| tests/test_special_xlog1py.py                             | test_special_xlog1py_float8                                              |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_large_upsample_axis                           |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_declines_oversized_tiles                      |      0 |       1 |        1 |
| tests/test_upsample_lanczos2d_aa.py                       | test_upsample_lanczos2d_aa_dispatch                                      |      0 |       1 |        1 |
| TOTAL                                                     |                                                                          |    243 |      17 |      260 |
