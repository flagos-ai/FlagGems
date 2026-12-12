|                             filepath                              |                                 function                                  | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                               | test_default_candidate_is_the_current_public_export                       |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_reference_candidate_does_not_lookup_the_public_export                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_missing_reference_is_explicit_before_any_candidate_lookup            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_omitted_reference_and_nested_mode_restoration                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_real_hooks_ref_mode_full_grid_and_call_report                        |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_real_hooks_default_and_external_overrides                            |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_missing_declaration_fails_only_when_enabled_and_selected             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_missing_or_unused_contract_cannot_pass                               |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_fixture_calls_do_not_replace_body                                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_fixture_contract_errors_are_failed_in_json                           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_valid_reference_capability_skip_is_not_validation                    |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_actual_benchmark_methods_require_reference_invocation                |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_options_are_validated_only_when_enabled                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_stable_state_skips_mode_resolution_and_device_changes_recheck        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_expired_auto_failure_invalidates_dispatch_even_after_idle            |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_environment_changes_recheck_and_removal_restores_state               |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_changed_mode_clears_compiled_entries                                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_failed_resolution_is_not_cached                                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_api_include_state_and_registry_changes_invalidate                    |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_live_mode_switches_preserve_default_cost_and_expanded                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_invalid_live_setting_raises_until_fixed                              |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_explicit_default_ignores_irrelevant_model_and_include_changes        |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_model_source_is_not_a_mode_selection_dependency                      |      1 |      0 |       0 |        1 |
| tests/flagtune/test_dispatch_state_cache.py                       | test_auto_fuse_invalidates_all_entries_for_the_same_model                 |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_status_uses_stderr_and_flush                                         |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_exception_chain_redacts_url_secrets                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_status_closed_stream_does_not_fail                                   |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                   | test_addmm_activation                                                     |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                   | test_addmm_activation_out                                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual                                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_alias                                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_level                                            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_non_float_dtypes                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_no_active_level                                  |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_shape_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_double_dual_rejected                             |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_dispatch_stability                               |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_requires_grad_primal                             |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_reentry_guard_requires_inference_mode            |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_inference_mode                                   |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_registration_wiring                              |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                             | test_sobol_engine_scramble_                                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_shapes                                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_dim_forms                                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_dim_forms_large                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_zero_nnz_and_zero_axis                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_noncontiguous                                   |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_stored_offsets                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_out                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_uncoalesced_self                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_duplicate_coordinates                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_special_values                                  |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_copy_special_values                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_regather_rejects_non_float_dtypes               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_dense_self                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_out_of_range_dim                       |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_aliased_dim                            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims            |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test_sparse_sum_backward_dispatch                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos                                                                 |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_registered_dispatch                                    |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_special_values                                         |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_noncontiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_fused_kernel_count                                     |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_accuracy                                         |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_list_output_size                                 |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_edge_cases                                       |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                        | test_add_rms_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                              | test_addmm_                                                               |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_registered_dispatch                                   |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_preserves_forward_view_semantics                      |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_single_kernel                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax                                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_accuracy_aminmax_no_dim                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax                                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_zero                                                        |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_inf                                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_int                                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_scalar                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_nan                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_non_contiguous                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_out_resizes_and_aliases                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_out_rejects_mismatch                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_empty_matches_aten                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_coordinate_view                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_no_dim_strided                                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_ties                                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_zero_ties_in_tail                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_selective_gradient                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_noncontiguous_and_nan                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                              | test_arange                                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2                                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_                                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__integer_rejects                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_special_values                                               |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_broadcast                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_range                                                        |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_integer                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_all_integer                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_boundary_values                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_noncontiguous                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_zero_size                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__range                                                       |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__noncontiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_default_storage_offset                      |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_noncontiguous                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_resizes                                 |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_aliases_input                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                   |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_float8_byte_path                            |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_float8_byte_path                        |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_singular                                              |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_bf16_broadcast_rounding                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_one_dim                                          |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_two_dim_identity                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_high_rank_identity                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_non_contiguous                                   |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_alias_semantics                                  |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dtype_neutrality                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_sized                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dispatch_stability                               |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                            | test_baddbmm_                                                             |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py                 | test_batch_norm_gather_stats_with_counts                                  |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_binary_cross_entropy_with_logits_backward                            |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_bce_backward_low_precision_boundaries                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                         | test_bitwise_not                                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                         | test_bitwise_not_                                                         |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor                                                   |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor_extremes                                          |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor_                                                  |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor__extremes                                         |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod                                                       |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_int_bool                                              |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_sequence_form                                         |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_row_order                                             |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_nan_inf                                               |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_empty_list                                    |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_multidim_input                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_mixed_device                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_mixed_dtype                                   |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_non_tensor                                    |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_backward_mixed_requires_grad                          |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short                                                           |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_strided                                                   |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_complex_real_component                                    |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                       | test_cdist_forward                                                        |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_channel_shuffle_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_real_dispatch                                               |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_uses_gems_compute                                           |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_cached_launch_stream_and_fresh_values                       |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_keeps_first_order_contract                                  |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp                                                                |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_                                                               |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward                                                       |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_grad                                    |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_input                                   |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_memory_format                                         |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_dtype_mismatched_grad                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_backward_accumulates_into_grad                        |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_is_an_identity_pass_through                           |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination                                           |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_higher_rank                               |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_extreme                                   |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_out                                       |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_byte                                      |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                            | test_constant_pad_nd_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                            | test_constant_pad_nd_backward_reference_grad_values                       |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                            | test_conv_tbc                                                             |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                            | test_conv_tbc_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution                                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_empty_batch                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_noncontiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_noncontiguous_weight                                     |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_spatial_rank                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_depthwise                                                |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_transposed                                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_bias_is_optional                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_non_positive_groups                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_input_channel_mismatch                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_groups_do_not_divide_channels                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_empty_weight                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_bias_shape_mismatch                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_rank_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_non_positive_stride                                      |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_non_positive_dilation                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_negative_padding                                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_output_padding_too_large                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_kernel_larger_than_padded_input                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_dilated_kernel_larger_than_input                         |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_rejects_complex                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_autograd_input_is_detached                               |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize                                                 |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_int                                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out                                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_identity_and_metadata                           |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_same_tensor_noop                                |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_cast                                            |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_strides                                         |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_alias                                       |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_options                                     |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward                                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_expanded_grad                                          |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_noncontiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_csr                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_bsr                                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_batched                                   |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_fresh_copy_contract                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_row_index_dtype                           |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_empty                                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_single_row                                |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_values_dtype                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_unsupported_layouts                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_contiguous_metadata                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_repeated_dispatch                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_dispatch_sentinel                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_fp64_split                                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward                                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_of_bound                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_edge_coordinates                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_all_out_of_bound                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_accumulation                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_non_finite_grid                          |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_non_finite_grad_output                   |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_float64                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_non_contiguous                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_empty                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_invalid_inputs                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out                                      |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_resize                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_resize_warns                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_strided                              |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_dtype_mismatch                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum                                                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_out                                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_random                                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_random_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_positive_definite                                                |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_negative_determinant                                             |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_diagonal                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_singular                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_empty                                                            |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_non_contiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_errors                                                           |      1 |      0 |       0 |        1 |
| tests/test_diagonal_backward.py                                   | test_diagonal_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_coo_all_sparse                                                  |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_coo_hybrid                                                      |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_matches_indices_formula                                         |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_empty                                                           |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_single_entry                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_uncoalesced                                                     |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_nan_inf_values_ignored                                          |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_dense_raises                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_compressed_layouts_raise                                        |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_dispatch_stability                                              |      1 |      0 |       0 |        1 |
| tests/test_dot.py                                                 | test_dot                                                                  |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_channelwise                                    |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_groupwise                                      |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_noncontiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_rounding_and_nibbles                           |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_invalid                                        |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_compile                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_weighted_empty_mapping                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_native                                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_zero_dimension                                |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_sparse_chunk_boundaries                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_sparse_mean_rounding                          |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_empty                                         |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_sparse_frequency_error                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_invalid                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_deterministic                                 |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_empty_table                                   |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_permuted                                                       |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty                                                                |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_default_dtype                                                  |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_bit_exact                                               |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_autograd                                                |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_non_contiguous                                          |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_dispatch                                                |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_                                                         |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_fast                                                     |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_backward_                                                |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_inplace_version                                          |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_lower_tail                                               |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_no_repeated_blocks                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_far_left_tail                                            |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_consecutive_calls_advance_generator                      |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_race_matches_categorical                                 |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics   |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous    |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty            |      1 |      0 |       0 |        1 |
| tests/test_fft.py                                                 | test_fft                                                                  |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                | test_fix_                                                                 |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                | test_fix__byte                                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor_noncontiguous_and_special_values           |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_scalar                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_scalar_tensor                                            |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor_out                                        |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_scalar_out                                        |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_scalar_tensor_out                                        |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_out_rejects_non_double_output                            |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                               | test_fmod_                                                                |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                               | test_fmod__byte                                                           |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                               | test_fmod__byte_tensor                                                    |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_operator_markers_are_declared                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_float                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_int                                           |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_bool                                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_complex                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_rejects_unsupported_dtype                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_list_lengths                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_mixed_shapes                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_empty_and_zero_dim                            |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_mixed_dtypes                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_layouts                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace_writes_through_views                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace_rejects_overlap                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace_rejects_promotion                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_error_parity                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_out_overload                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_registration_is_live                                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_launch_count_is_independent_of_list_length             |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_launch_count_scales_with_dtype_groups                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_launch_count_with_heterogeneous_numel                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_complex_large                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_abs_complex_large                                   |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm                                                       |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_zero_size                                             |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_duplicate_dim                                         |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                                  | test_fused_add_rms_norm                                                   |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_int                                                   |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_noncontiguous                                         |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_high_rank                                             |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_out_high_rank                                         |      1 |      0 |       0 |        1 |
| tests/test_geglu.py                                               | test_geglu                                                                |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                             | test_glu_jvp                                                              |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                             | test_glu_jvp_non_contiguous                                               |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_accuracy_grid_sampler_2d_backward_grad_input_only                    |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_accuracy_grid_sampler_2d_backward_grad_grid_only                     |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_out_of_range_grid                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_bicubic_raises                              |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_reflection_boundaries                       |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                 | test_gru                                                                  |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                 | test_gru_data                                                             |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                          | test_hardshrink                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                          | test_hardshrink_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                                   | test_hardtanh_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct                                            |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_range                                 |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_weight                                |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_density                               |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bins_tensor                                       |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bins_tensor_nonuniform                            |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                               | test_hypot                                                                |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                               | test_hypot_out                                                            |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                            | test_special_gammaincc                                                    |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                            | test_igammac_                                                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_scalar_                                                   |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_tensor_value                                              |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_duplicate_index                                           |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_large_row_fill                                            |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_grid_stride                                               |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_noncontiguous_int32_inplace                               |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy                                                         |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy_empty                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_empty                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_out                                                    |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_out_noncontiguous_out                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_noncoo_layout_raises_not_implemented                   |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                          | test_ior_scalar                                                           |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                            | test_isfinite                                                             |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                                | test_ixor                                                                 |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                                | test_ixor_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm                                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm                                                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_fp32_affine                                               |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm_statistics                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_statistics_dtype_matches_aten                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_large_m                                          |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_output_mask                                      |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_from_forward                                     |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm_fp32_statistics                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_nvidia_paths                                              |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_fp32_affine_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_empty_rows                                                |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp                                                                 |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_                                                                |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_scalar                                                          |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_scalar_                                                         |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_tensor_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_scalar_backward                                                 |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_requires_explicit_opt_in                              |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_unsupported_triton_uses_generic_binding                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                          | test_linalg_eig                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                          | test_linalg_eig_batched                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                                   | test_linalg_ldl_factor                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve_batched                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot_out                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot_out_noncontiguous                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_error_linalg_multi_dot_requires_two_tensors                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_lower_left                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_upper_left                                                           |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_right                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_unitriangular                                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_batched                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_batched_multiblock                                                   |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_grid_above_core_count                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_linalg_solve_triangular_out                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_residual_f64                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_empty                                                                |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_large_n_f64                                                          |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_input_only                                      |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_weight_only                                     |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_bias_only                                       |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                         | test_log_normal_                                                          |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_positive_definite                                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_batch                                                         |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4                                          |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4_nonfinite                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4_stable_lu                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4_pathological                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_negative_and_singular                                         |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_tiny_nonzero_pivots                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_noncontiguous_and_exported_api                                |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_rejects_complex                                               |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_rejects_autograd                                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_errors                                                        |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                            | test_logspace                                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack                                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_unpack_data_false                                          |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_unpack_pivots_false                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_batched                                                    |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_out                                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_backward_entry                                             |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_backward_batched                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_backward_nondifferentiable_outputs                         |      1 |      0 |       0 |        1 |
| tests/test_lu_unpack.py                                           | test_lu_unpack_backward_dispatch                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                         | test_masked_fill                                                          |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                         | test_masked_fill_                                                         |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                         | test_masked_fill_scalar                                                   |      1 |      0 |       0 |        1 |
| tests/test_masked_fill.py                                         | test_masked_fill_scalar_                                                  |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                     | test_matmul_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                     | test_matmul_backward_self_only                                            |      1 |      0 |       0 |        1 |
| tests/test_matmul_backward.py                                     | test_matmul_backward_other_only                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                          | test_max_pool1d                                                           |      1 |      0 |       0 |        1 |
| tests/test_max_pool1d.py                                          | test_max_pool1d_default_stride                                            |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum                                                              |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_cpu_scalar_operand                                           |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_cpu_scalar_precision                                         |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_rejects_non_scalar_cpu_operand                               |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_ties                                                |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_special_values                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_signed_zeros                                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_single_sided                                        |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_broadcast                                           |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_expanded_grad                                       |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_mixed_dtype                                         |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_float64                                             |      1 |      0 |       0 |        1 |
| tests/test_maximum.py                                             | test_maximum_backward_empty_broadcast                                     |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_shape                               |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_unsupported_dtype                       |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_padding                             |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_stride                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_groups                              |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_bad_input_size                          |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_none_operand                            |      1 |      0 |       0 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_dense_operand                           |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim                                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_int_dtype                                                    |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_intlist_overload                                             |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_identity                                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_result_aliases_input                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_non_contiguous_input                                         |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_empty_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_autograd                                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_out_of_range                                                 |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_destination_out_of_range                                     |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_length_mismatch                                              |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_repeated_axis                                                |      1 |      0 |       0 |        1 |
| tests/test_movedim.py                                             | test_movedim_0d_out_of_range                                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward                                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_empty_batch                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_nan_and_inf                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_watchdog_path             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_full_target               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_duplicate                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_duplicate_tail            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_empty_prefix              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_large_class_bucket_boundaries         |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_many_rows_target_length_reduce        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_target_values_raise           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_after_distant_sentinel_raises |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_target_metadata_raises        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_invalid_input_shape_raises            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_backward                              |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_backward_dtypes                       |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_forward.py                      | test_multilabel_margin_loss_forward_backward_single_kernel                |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_.py                                         | test_nan_to_num_                                                          |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num_.py                                         | test_nan_to_num__low_precision                                            |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                                | test_backward                                                             |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                                | test_dispatch_and_compute                                                 |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                                | test_saved_hooks_and_fresh_data                                           |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy_backward.py                                | test_nondefault_stream                                                    |      1 |      0 |       0 |        1 |
| tests/test_native_norm.py                                         | test_native_norm                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_basic                      |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_int64_sizes                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_empty_and_scalar_paths     |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_zero_components            |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_int32_truncation           |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_non_contiguous_raw_read    |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_dtype_error                |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_dim_error                  |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_constructs_nested_tensor   |      1 |      0 |       0 |        1 |
| tests/test_nested_compute_contiguous_strides_offsets.py           | test_nested_compute_contiguous_strides_offsets_dispatch_and_repeatability |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                      | test_nested_tensor_from_tensor_list                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_tensor_list.py                      | test_dispatch_reaches_gems_impl                                           |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                             | test_nested_view_from_jagged_basic                                        |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                             | test_nested_view_from_jagged_batch_sizes                                  |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                             | test_nested_view_from_jagged_with_lengths                                 |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                             | test_nested_view_from_jagged_minmax_seqlen                                |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                             | test_nested_view_from_jagged_ragged_idx                                   |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_jagged.py                             | test_nested_view_from_jagged_int32_offsets                                |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d.py                                          | test_nll_loss2d                                                           |      1 |      0 |       0 |        1 |
| tests/test_nll_loss2d.py                                          | test_nll_loss2d_backward                                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_model_loaded_once_per_version                                        |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                     | test_proposer_cache_separates_outer_package_versions                      |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                   | test_beam_search_score                                                    |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                   | test_beam_search_score_                                                   |      0 |      0 |       1 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_fp8                                       |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward                                            |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_hygon_alignment                               |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_legacy_ascend_empty_table_invalid             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_iluvatar_max                                  |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_iluvatar_masked_indices                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm_mthreads_outlier_mean                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_mthreads_vendor_dispatch                         |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_contract                                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_strides                                                    |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_special_values                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_real_shape                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_errors                                                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_exact_segments                                             |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_core_shapes                                                |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_large_normalized_extents                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_saved_statistics_backward                                 |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_no_tle_fallback                                                      |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                         | test_metax_masked_fill_broadcast_expands_input                            |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                         | test_metax_masked_fill_preserves_dtype_precision                          |      0 |      0 |       1 |        1 |
| tests/test_masked_fill.py                                         | test_metax_masked_fill_rejects_invalid_arguments                          |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_public_linear_rejects_mismatched_k_before_launch                     |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_public_linear_valid_dimensions_match_reference                       |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_public_linear_matches_fp64_and_keeps_default_configs                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_public_linear_registered_aten_path                                   |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_tuned_linear_capture_and_two_replays                                 |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_parameter_metadata_and_values_preserved                              |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_public_selection_exclusion_branches                                  |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_selection_metadata_rejections                                        |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_tuned_numerical_boundaries                                           |      0 |      0 |       1 |        1 |
| tests/test_metax_linear.py                                        | test_tuned_nonfinite_inputs                                               |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight                                         |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_size_inferred                           |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_params                                  |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_out                                     |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_special_values                          |      0 |      0 |       1 |        1 |
| tests/test_mkldnn_reorder_conv2d_weight.py                        | test_mkldnn_reorder_conv2d_weight_rejects_backward                        |      0 |      0 |       1 |        1 |
| tests/test_libentry_cached_binding.py                             | test_generic_and_cached_binding_agree                                     |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_current_tensors_and_unspecialized_values_are_not_frozen              |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_defaults_and_explicit_keyword_values_share_correct_plan              |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_unspecialized_integer_width_matches_generic                          |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry                 |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_preserves_backend_tensor_specialization               |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_custom_constexpr_uses_generic_fallback                               |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_hooks_receive_current_arguments                                      |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_replaced_kernel_cache_entry_refreshes_launch_constants               |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_launch_plan_does_not_retain_input_tensors                            |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_offline_benchmark_clear_also_releases_launch_plans                   |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_disabled_binding_does_not_enter_fast_path                            |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cold_launch_uses_generic_path                                        |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_preserves_custom_specialization_key                   |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_binding_plans_are_scoped_to_device                                   |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_mode_change_clears_cached_binding_plans                              |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                           |    570 |     16 |      42 |      628 |
|                        filepath                         |                              function                               | passed | skipped | SUBTOTAL |
| ------------------------------------------------------- | ------------------------------------------------------------------- | -----: | ------: | -------: |
| tests/test_nnz.py                                       | test_nnz_coo_plain                                                  |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_coo_hybrid                                                 |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_matches_values_formula                                     |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_empty                                                      |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_single_entry                                               |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_uncoalesced                                                |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_zero_values_still_count                                    |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_compressed_layouts                                         |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_compressed_batched                                         |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_compressed_zero_nnz                                        |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_dense_raises                                               |      1 |       0 |        1 |
| tests/test_nnz.py                                       | test_nnz_dispatch_stability                                         |      1 |       0 |        1 |
| tests/test_normal_functional.py                         | test_normal_functional                                              |      1 |       0 |        1 |
| tests/test_ones.py                                      | test_ones                                                           |      1 |       0 |        1 |
| tests/test_ones.py                                      | test_ones_empty                                                     |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                      | test_pack_padded_sequence                                           |      1 |       0 |        1 |
| tests/test_pack_padded_sequence.py                      | test_pack_padded_sequence_ragged_lengths                            |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_registers_operators_to_torch_ops_namespace                     |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_idempotent_multiple_calls                                      |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_callable                                          |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_with_clamp_callable                               |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_rms_norm_callable                                              |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_dtypes                                            |      1 |       0 |        1 |
| tests/test_patch_empyt_vllm.py                          | test_silu_and_mul_shapes                                            |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse                                                       |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_rcond                                                 |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_batch_above_cuda_grid_y_limit                         |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_noncontiguous                                         |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_empty                                                 |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_rcond_and_rank_deficiency                             |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_nonfinite                                             |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_invalid_input                                         |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_autograd                                              |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_large_multitile_and_moore_penrose                     |      1 |       0 |        1 |
| tests/test_pinverse.py                                  | test_pinverse_non_diagonal_difficult_inputs                         |      1 |       0 |        1 |
| tests/test_polar.py                                     | test_polar                                                          |      1 |       0 |        1 |
| tests/test_prod.py                                      | test_prod                                                           |      1 |       0 |        1 |
| tests/test_prod.py                                      | test_prod_dim_int                                                   |      1 |       0 |        1 |
| tests/test_prod.py                                      | test_prod_dim_multi_tile                                            |      1 |       0 |        1 |
| tests/test_quantized_gru.py                             | test_quantized_gru                                                  |      1 |       0 |        1 |
| tests/test_quantized_gru.py                             | test_quantized_gru_packed_data                                      |      1 |       0 |        1 |
| tests/test_randint.py                                   | test_randint                                                        |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_uses_flag_gems_view_path                                  |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_complex_view_semantics                                    |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_noncontiguous_complex_view                                |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_non_complex_returns_input                                 |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_float8_returns_input                                      |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_autograd_view_relation                                    |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_view_version_tracking                           |      1 |       0 |        1 |
| tests/test_real.py                                      | test_real_conjugate_nonleaf_inplace_view_replay                     |      1 |       0 |        1 |
| tests/test_reglu.py                                     | test_reglu                                                          |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat                                                         |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward                                                |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_zero_repeat                                    |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_registered_dispatch                            |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_noncontiguous                                  |      1 |       0 |        1 |
| tests/test_repeat.py                                    | test_repeat_backward_single_kernel                                  |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy                                    |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_noncontiguous_input                |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_storage_offset                     |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_independent_storage                |      1 |       0 |        1 |
| tests/test_reshape_alias_copy.py                        | test_accuracy_reshape_alias_copy_zero_dim                           |      1 |       0 |        1 |
| tests/test_resolve_conj.py                              | test_resolve_conj                                                   |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell                                         |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_non_contiguous                          |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_zero_sized                              |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_invalid_input                           |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_complex_rejected                        |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_autograd_graph                          |      1 |       0 |        1 |
| tests/test_rnn_tanh_cell.py                             | test_accuracy_rnn_tanh_cell_keyword_arguments                       |      1 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu                                                          |      1 |       0 |        1 |
| tests/test_rrelu.py                                     | test_rrelu_                                                         |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_runtime_tuple_keys_preserve_nested_abi_without_values          |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_do_not_keep_tensor_storage_alive             |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_tensor_tuple_keys_include_dtype_and_alignment                  |      1 |       0 |        1 |
| tests/test_runtime_argument_keys.py                     | test_pointwise_schema_preserves_explicit_constexpr_arguments        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps                      |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_all_negative_logits  |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_weights_match_output |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_forward                                         |      1 |       0 |        1 |
| tests/test_scaled_softmax.py                            | test_scaled_softmax_backward                                        |      1 |       0 |        1 |
| tests/test_select_scatter.py                            | test_select_scatter                                                 |      1 |       0 |        1 |
| tests/test_select_scatter.py                            | test_select_scatter_with_self_overlapping_input                     |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_vjp                                                            |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_always_zero                                               |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_registered_forward_backward                                    |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_pointwise_autograd                                             |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_fresh_gradients                                       |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_current_stream_and_hooks                              |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_prepared_saved_tensor_hook_layout                              |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_gradient_is_independent_and_writable                      |      1 |       0 |        1 |
| tests/test_sign_backward.py                             | test_sign_backward_does_not_retain_input_values                     |      1 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward                                                 |      1 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward_oob_end                                         |      1 |       0 |        1 |
| tests/test_slice_backward.py                            | test_slice_backward_oob_start                                       |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d                                            |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_geometry                                   |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_int_vs_triple_args                         |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_unbatched_input                            |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_non_contiguous                             |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_out                                        |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_out_unbatched                              |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_empty_output                               |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_empty_batch                                |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_zero_in_channels                           |      1 |       0 |        1 |
| tests/test_slow_conv_dilated3d.py                       | test_slow_conv_dilated3d_invalid_arguments                          |      1 |       0 |        1 |
| tests/test_soft_margin_loss_backward.py                 | test_soft_margin_loss_backward                                      |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm                                                   |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_broadcast                                         |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out                                               |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_noncontiguous                                     |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_rejects_shape_mismatch                            |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_dense_mat1_fallback                               |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_dense_mat1_uses_gems_addmm                        |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out_resize                                        |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_dispatch_reaches_gems_impl                                     |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_sparse_addmm_out_dense_mat1                                    |      1 |       0 |        1 |
| tests/test_sparse_addmm.py                              | test_out_overload_dispatch_reaches_gems_impl                        |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_explicit_size                         |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_infer_size                            |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_rejects_bad_layout                    |      1 |       0 |        1 |
| tests/test_sparse_compressed_tensor.py                  | test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap    |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum                                                 |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_keeps_layout_not_values                         |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_explicit_zeros                                  |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_empty_input                                     |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_dtype                                           |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_unsorted_columns                                |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_out                                             |      1 |       0 |        1 |
| tests/test_sparse_csr_sum.py                            | test_sparse_csr_sum_rejects_bad_request                             |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__identity                                        |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__sparse_dims_grow                                |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__hybrid_sparse_dims_grow                         |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow                                 |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__dense_dims_grow_complex                         |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__empty_reinterpret                               |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__non_empty_rejects                               |      1 |       0 |        1 |
| tests/test_sparse_resize_.py                            | test_sparse_resize__rejects_non_coo                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_empty                                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_default_uncoalesced                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype                                               |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim                                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_all                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_dtype                                           |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_negative                                        |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_keeps_structural_zeros                          |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_hybrid_dense_dims                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_input                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_zero_size_dims                                      |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_integer_promotion                                   |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_duplicate_dim_raises                                |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_out_of_range_dim_raises                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dense_input_raises                                  |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_csr_input_raises                                    |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dim_out_dtype_mismatch_raises                       |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_dtype_accumulator_precision                         |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_complex                                             |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_reaches_gems_impl                                     |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_dispatch_covers_every_overload                                 |      1 |       0 |        1 |
| tests/test_sparse_sum.py                                | test_sparse_sum_uncoalesced_matches_aten                            |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u                                 |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u_tensor_n                        |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u_guard_scalar                    |      1 |       0 |        1 |
| tests/test_special_chebyshev_polynomial_u.py            | test_special_chebyshev_polynomial_u_guard_tensor                    |      1 |       0 |        1 |
| tests/test_special_expit.py                             | test_special_expit                                                  |      1 |       0 |        1 |
| tests/test_special_i1.py                                | test_special_i1                                                     |      1 |       0 |        1 |
| tests/test_special_i1.py                                | test_special_i1_out                                                 |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp                                              |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_multi_dim                                    |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_single_element                               |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_large_values                                 |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_negative_large_values                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_all_negative_inf                             |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_zeros                                        |      1 |       0 |        1 |
| tests/test_special_logsumexp.py                         | test_special_logsumexp_extreme_mixed                                |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round                                                  |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_out                                              |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_midpoints                                        |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_decimals                                         |      1 |       0 |        1 |
| tests/test_special_round.py                             | test_special_round_out_decimals                                     |      1 |       0 |        1 |
| tests/test_special_softmax.py                           | test_special_softmax                                                |      1 |       0 |        1 |
| tests/test_special_softmax.py                           | test_special_softmax_with_dtype                                     |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_config_round_trip                                              |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_benchmark_round_trip                                           |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_reload_existing_db_via_automap                                 |      1 |       0 |        1 |
| tests/test_sql_persistent_model.py                      | test_blob_mode_round_trip                                           |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum                                                            |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum_dim                                                        |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum_dim_out                                                    |      1 |       0 |        1 |
| tests/test_sum.py                                       | test_sum_out                                                        |      1 |       0 |        1 |
| tests/test_sym_size.py                                  | test_sym_size                                                       |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot                                                      |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_out                                                  |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_invalid_dims                                         |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_dtype_device_validation                              |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_out_contract                                         |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_unsupported_dtypes                                   |      1 |       0 |        1 |
| tests/test_tensordot.py                                 | test_tensordot_backward                                             |      1 |       0 |        1 |
| tests/test_thnn_fused_lstm_cell_backward_impl.py        | test_thnn_fused_lstm_cell_backward_impl                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices                                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices                                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_default_options                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_default_options                                   |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_sparse_int64_extremes                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_sparse_int64_extremes                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_far_offset_fast_paths                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_far_offset_fast_paths                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_int32_emitted_value_boundary                      |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_int32_emitted_value_boundary                      |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_unrepresentable_int32_value               |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_unrepresentable_int32_value               |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_invalid_arguments                                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_invalid_arguments                                 |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_size_overflow                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_size_overflow                             |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_tril_indices_rejects_allocation_size_overflow                  |      1 |       0 |        1 |
| tests/test_triangular_indices.py                        | test_triu_indices_rejects_allocation_size_overflow                  |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc                                                          |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_                                                         |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_special_values                                           |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_always_rounds_towards_zero                               |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_integer_input                                            |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_small_int_input                                          |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_non_contiguous                                           |      1 |       0 |        1 |
| tests/test_trunc.py                                     | test_trunc_empty                                                    |      1 |       0 |        1 |
| tests/test_uniform_.py                                  | test_uniform_                                                       |      1 |       0 |        1 |
| tests/test_unsafe_masked_index.py                       | test_unsafe_masked_index                                            |      1 |       0 |        1 |
| tests/test_upsample_bilinear2d_aa_backward.py           | test_upsample_bilinear2d_aa_backward                                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward                                    |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input                         |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_contiguous              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_channels_last_tiles                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_strided_tiles                      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_cpu_legacy_reference               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_native_device_scales               |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_scale_contract                     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_scale_contract          |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_resize                  |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_grad_input_mismatch                |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_invalid                            |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_requires_positive_scales           |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_deterministic                      |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_accumulates_fp32                   |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_preserves_fp64                     |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_uint8                              |      1 |       0 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_int64_address                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward                              |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_uint8                        |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_noncontiguous                |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact3d_backward.py         | test_upsample_nearest_exact3d_backward_grad_input                   |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args                                |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args_invalid_indices                |      1 |       0 |        1 |
| tests/test_validate_sparse_csc_tensor_args.py           | test_validate_sparse_csc_tensor_args_invalid_metadata               |      1 |       0 |        1 |
| tests/test_vdot.py                                      | test_vdot                                                           |      1 |       0 |        1 |
| tests/test_weight_int4pack_mm_with_scales_and_zeros.py  | test_weight_int4pack_mm_with_scales_and_zeros                       |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy                                                          |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_out                                                      |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_special_values                                           |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_tensor_scalar                                            |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_tensor_scalar_out                                        |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_scalar_tensor                                            |      1 |       0 |        1 |
| tests/test_xlogy.py                                     | test_xlogy_scalar_tensor_out                                        |      1 |       0 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_scaled_dot_product_attention_math_for_mps_negative_nonsquare   |      0 |       1 |        1 |
| tests/test_scaled_dot_product_attention_math_for_mps.py | test_kunlunxin_flash_negative_tail                                  |      0 |       1 |        1 |
| tests/test_sign_backward.py                             | test_backward_input_device_guard                                    |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py         | test_stage_deepseek_v4_mega_moe_inputs_accuracy                     |      0 |       1 |        1 |
| tests/test_stage_deepseek_v4_mega_moe_inputs.py         | test_stage_deepseek_v4_mega_moe_inputs_rejects_bad_hidden_size      |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_full_reduction_fp16_partial_overflow                   |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_large_ascend_reduction_tile                                |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_ascend_grid_stride                                         |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_launch_grid_limit                                          |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_empty_output_does_not_launch                           |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_real_core_dim_limit                                    |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_forced_grid_stride                                     |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_grid_stride_noncontiguous_dtype                        |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_broadcast_gradient_core_dim                            |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_full_reduction_forced_grid_stride                          |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_empty_review                                           |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_empty_review                                               |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_out_noncontiguous_review                                   |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_partial_precision_review                                   |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_bool_counts_true                                       |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_narrow_int_accumulates_in_int64                        |      0 |       1 |        1 |
| tests/test_sum.py                                       | test_sum_dim_out_preserves_strided_buffer                           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8_grouped_scale_nvidia                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_w8a16_fp8_row_scale                                       |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_edges                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_all_encodings                                         |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_empty                                                 |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_strides_graph_and_ties                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_validation                                            |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_partition_tails                                       |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_single_group_scales                                   |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_ascend                                                |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_edges_ascend                                          |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_maximum_row_ascend                                    |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_all_finite_encodings_ascend                           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_graph_replay_changed_inputs_ascend                    |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_large_cutoff_ties_and_zero_scale_ascend               |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_unaligned_storage_and_current_stream_ascend           |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_large_k_ascend                                        |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_over_sort_capacity_ascend                             |      0 |       1 |        1 |
| tests/test_topk_w8a16_fp8.py                            | test_topk_fp8_output_dtype_and_strides_ascend                       |      0 |       1 |        1 |
| tests/test_trunc.py                                     | test_trunc_float8_byte_path                                         |      0 |       1 |        1 |
| tests/test_upsample_nearest2d_backward.py               | test_upsample_nearest2d_backward_iluvatar_rejects_fp64              |      0 |       1 |        1 |
| TOTAL                                                   |                                                                     |    265 |      44 |      309 |
