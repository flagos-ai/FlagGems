|                             filepath                              |                                function                                 | passed | failed | skipped | SUBTOTAL |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------- | -----: | -----: | ------: | -------: |
| tests/core/test_ref_as_candidate.py                               | test_default_candidate_is_the_current_public_export                     |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_reference_candidate_does_not_lookup_the_public_export              |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_missing_reference_is_explicit_before_any_candidate_lookup          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_omitted_reference_and_nested_mode_restoration                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_real_hooks_ref_mode_full_grid_and_call_report                      |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_real_hooks_default_and_external_overrides                          |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_missing_declaration_fails_only_when_enabled_and_selected           |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_missing_or_unused_contract_cannot_pass                             |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_fixture_calls_do_not_replace_body                                  |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_fixture_contract_errors_are_failed_in_json                         |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_valid_reference_capability_skip_is_not_validation                  |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_actual_benchmark_methods_require_reference_invocation              |      1 |      0 |       0 |        1 |
| tests/core/test_ref_as_candidate.py                               | test_options_are_validated_only_when_enabled                            |      1 |      0 |       0 |        1 |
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
| tests/flagtune/test_status.py                                     | test_status_uses_stderr_and_flush                                       |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_exception_chain_redacts_url_secrets                                |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_status_closed_stream_does_not_fail                                 |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                   | test_addmm_activation                                                   |      1 |      0 |       0 |        1 |
| tests/test__addmm_activation.py                                   | test_addmm_activation_out                                               |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual                                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_alias                                          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_level                                          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_non_float_dtypes                               |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_no_active_level                                |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_shape_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_double_dual_rejected                           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_requires_grad_primal                           |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_reentry_guard_requires_inference_mode          |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_inference_mode                                 |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_normal_mode_dispatch_bypasses_override         |      1 |      0 |       0 |        1 |
| tests/test__make_dual.py                                          | test_accuracy__make_dual_registration_wiring                            |      1 |      0 |       0 |        1 |
| tests/test__sobol_engine_scramble_.py                             | test_sobol_engine_scramble_                                             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward                                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_shapes                                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_dim_forms                                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_dim_forms_large                               |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_zero_nnz_and_zero_axis                        |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_noncontiguous                                 |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_stored_offsets                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_out                                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_uncoalesced_self                              |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_duplicate_coordinates                         |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_special_values                                |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_copy_special_values                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_regather_rejects_non_float_dtypes             |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_dense_self                           |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_out_of_range_dim                     |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_aliased_dim                          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test__sparse_sum_backward_negative_sparse_grad_for_summed_dims          |      1 |      0 |       0 |        1 |
| tests/test__sparse_sum_backward.py                                | test_sparse_sum_backward_dispatch                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos                                                               |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_registered_dispatch                                  |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_special_values                                       |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_noncontiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_acos.py                                                | test_acos_backward_fused_kernel_count                                   |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_accuracy                                       |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_list_output_size                               |      1 |      0 |       0 |        1 |
| tests/test_adaptive_max_pool1d.py                                 | test_adaptive_max_pool1d_edge_cases                                     |      1 |      0 |       0 |        1 |
| tests/test_add_rms_norm.py                                        | test_add_rms_norm                                                       |      1 |      0 |       0 |        1 |
| tests/test_addmm_.py                                              | test_addmm_                                                             |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_registered_dispatch                                 |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_preserves_forward_view_semantics                    |      1 |      0 |       0 |        1 |
| tests/test_alias.py                                               | test_alias_backward_single_kernel                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax                                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_accuracy_aminmax_no_dim                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax                                                           |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_zero                                                      |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_inf                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_int                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_scalar                                                    |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test__aminmax_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_nan                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_non_contiguous                                  |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_out_resizes_and_aliases                         |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_out_rejects_mismatch                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_underscore_aminmax_empty_matches_aten                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_coordinate_view                                            |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_no_dim_strided                                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward                                                   |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_ties                                              |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_zero_ties_in_tail                                 |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_selective_gradient                                |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_registered_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_noncontiguous_and_nan                             |      1 |      0 |       0 |        1 |
| tests/test_aminmax.py                                             | test_aminmax_backward_single_kernel                                     |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                              | test_arange                                                             |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                              | test_arange_default_floating_dtype                                      |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                              | test_arange_fp64_scalar_bits                                            |      1 |      0 |       0 |        1 |
| tests/test_arange.py                                              | test_arange_scalar_conversion_and_length                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2                                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_                                                           |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__integer_rejects                                           |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_special_values                                             |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_broadcast                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_range                                                      |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_integer                                                    |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_all_integer                                                |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_boundary_values                                            |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_noncontiguous                                              |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2_zero_size                                                  |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__range                                                     |      1 |      0 |       0 |        1 |
| tests/test_arctan2.py                                             | test_arctan2__noncontiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy                                           |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_default_storage_offset                    |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_noncontiguous                         |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_resizes                               |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_aliases_input                         |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_dtype_mismatch_raises                 |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_float8_byte_path                          |      1 |      0 |       0 |        1 |
| tests/test_as_strided_copy.py                                     | test_accuracy_as_strided_copy_out_float8_byte_path                      |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_singular                                            |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |        1 |
| tests/test_atan2_backward.py                                      | test_atan2_backward_bf16_broadcast_rounding                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_complex                                        |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_one_dim                                        |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_two_dim_identity                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_high_rank_identity                             |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_non_contiguous                                 |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_alias_semantics                                |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dtype_neutrality                               |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_zero_sized                                     |      1 |      0 |       0 |        1 |
| tests/test_atleast_2d.py                                          | test_accuracy_atleast_2d_dispatch_stability                             |      1 |      0 |       0 |        1 |
| tests/test_baddbmm_.py                                            | test_baddbmm_                                                           |      1 |      0 |       0 |        1 |
| tests/test_batch_norm_gather_stats_with_counts.py                 | test_batch_norm_gather_stats_with_counts                                |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_binary_cross_entropy_with_logits_backward                          |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |        1 |
| tests/test_binary_cross_entropy_with_logits_backward.py           | test_bce_backward_low_precision_boundaries                              |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                         | test_bitwise_not                                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_not.py                                         | test_bitwise_not_                                                       |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor                                                 |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor_extremes                                        |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor_                                                |      1 |      0 |       0 |        1 |
| tests/test_bitwise_xor_tensor.py                                  | test_bitwise_xor_tensor__extremes                                       |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod                                                     |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_int_bool                                            |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_sequence_form                                       |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_non_contiguous                                      |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_row_order                                           |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_nan_inf                                             |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_empty_list                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_multidim_input                              |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_mixed_device                                |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_mixed_dtype                                 |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_rejects_non_tensor                                  |      1 |      0 |       0 |        1 |
| tests/test_cartesian_prod.py                                      | test_cartesian_prod_backward_mixed_requires_grad                        |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short                                                         |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_strided                                                 |      1 |      0 |       0 |        1 |
| tests/test_cast_Short.py                                          | test_cast_Short_complex_real_component                                  |      1 |      0 |       0 |        1 |
| tests/test_cdist_forward.py                                       | test_cdist_forward                                                      |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_channel_shuffle_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_real_dispatch                                             |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_uses_gems_compute                                         |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_cached_launch_stream_and_fresh_values                     |      1 |      0 |       0 |        1 |
| tests/test_channel_shuffle_backward.py                            | test_backward_keeps_first_order_contract                                |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp                                                              |      1 |      0 |       0 |        1 |
| tests/test_clamp.py                                               | test_clamp_                                                             |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward                                                     |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_grad                                  |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_noncontiguous_input                                 |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_memory_format                                       |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_dtype_mismatched_grad                               |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_backward_accumulates_into_grad                      |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_empty                                               |      1 |      0 |       0 |        1 |
| tests/test_clone_backward.py                                      | test_clone_backward_is_an_identity_pass_through                         |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination                                         |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_higher_rank                             |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_extreme                                 |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_out                                     |      1 |      0 |       0 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_byte                                    |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                            | test_constant_pad_nd_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_constant_pad_nd_backward.py                            | test_constant_pad_nd_backward_reference_grad_values                     |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                            | test_conv_tbc                                                           |      1 |      0 |       0 |        1 |
| tests/test_conv_tbc.py                                            | test_conv_tbc_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution                                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_empty_batch                                            |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_noncontiguous_input                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_noncontiguous_weight                                   |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_spatial_rank                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_depthwise                                              |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_transposed                                             |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_bias_is_optional                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_non_positive_groups                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_input_channel_mismatch                                 |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_groups_do_not_divide_channels                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_empty_weight                                           |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_bias_shape_mismatch                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_rank_mismatch                                          |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_non_positive_stride                                    |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_non_positive_dilation                                  |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_negative_padding                                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_output_padding_too_large                               |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_kernel_larger_than_padded_input                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_dilated_kernel_larger_than_input                       |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_rejects_complex                                        |      1 |      0 |       0 |        1 |
| tests/test_convolution.py                                         | test_convolution_autograd_input_is_detached                             |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize                                               |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_int                                           |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out                                           |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_identity_and_metadata                         |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_same_tensor_noop                              |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_cast                                          |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_strides                                       |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_alias                                     |      1 |      0 |       0 |        1 |
| tests/test_copy_from_and_resize.py                                | test_copy_from_and_resize_out_options                                   |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward                                                      |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_expanded_grad                                        |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_noncontiguous_input                                  |      1 |      0 |       0 |        1 |
| tests/test_cosh_backward.py                                       | test_cosh_backward_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_csr                                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_bsr                                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_batched                                 |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_fresh_copy_contract                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_row_index_dtype                         |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_empty                                   |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_single_row                              |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_values_dtype                            |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_unsupported_layouts                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_contiguous_metadata                     |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_repeated_dispatch                       |      1 |      0 |       0 |        1 |
| tests/test_crow_indices_copy.py                                   | test_accuracy_crow_indices_copy_dispatch_sentinel                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward_fp64_split                               |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward                                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_of_bound                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_edge_coordinates                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_all_out_of_bound                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_accumulation                           |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_non_finite_grid                        |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_non_finite_grad_output                 |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_float64                                |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_non_contiguous                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_empty                                  |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_invalid_inputs                         |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out                                    |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_resize                             |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_resize_warns                       |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_strided                            |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_out_dtype_mismatch                     |      1 |      0 |       0 |        1 |
| tests/test_cudnn_grid_sampler_backward.py                         | test_cudnn_grid_sampler_backward_dispatch                               |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum                                                             |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_cumsum.py                                              | test_cumsum_out                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_random                                                         |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_random_batch                                                   |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_positive_definite                                              |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_negative_determinant                                           |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_diagonal                                                       |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_singular                                                       |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_empty                                                          |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_non_contiguous                                                 |      1 |      0 |       0 |        1 |
| tests/test_det.py                                                 | test_det_errors                                                         |      1 |      0 |       0 |        1 |
| tests/test_diagonal_backward.py                                   | test_diagonal_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_coo_all_sparse                                                |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_coo_hybrid                                                    |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_matches_indices_formula                                       |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_empty                                                         |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_single_entry                                                  |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_uncoalesced                                                   |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_nan_inf_values_ignored                                        |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_dense_raises                                                  |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_compressed_layouts_raise                                      |      1 |      0 |       0 |        1 |
| tests/test_dimI.py                                                | test_dimI_dispatch_stability                                            |      1 |      0 |       0 |        1 |
| tests/test_dot.py                                                 | test_dot                                                                |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_channelwise                                  |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_groupwise                                    |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_noncontiguous                                |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_rounding_and_nibbles                         |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_invalid                                      |      1 |      0 |       0 |        1 |
| tests/test_dyn_quant_matmul_4bit.py                               | test_dyn_quant_matmul_4bit_compile                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward                                             |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_weighted_empty_mapping                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_native                                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_zero_dimension                              |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_sparse_chunk_boundaries                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_sparse_mean_rounding                        |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_empty                                       |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_sparse_frequency_error                      |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_invalid                                     |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_deterministic                               |      1 |      0 |       0 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_empty_table                                 |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_permuted                                                     |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_empty.py                                               | test_empty_default_dtype                                                |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_bit_exact                                             |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_autograd                                              |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_erf_backward.py                                        | test_erf_backward_dispatch                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_                                                       |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_fast                                                   |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_backward_                                              |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_inplace_version                                        |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_lower_tail                                             |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_no_repeated_blocks                                     |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_far_left_tail                                          |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_consecutive_calls_advance_generator                    |      1 |      0 |       0 |        1 |
| tests/test_exponential_.py                                        | test_exponential_race_matches_categorical                               |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward                |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_mask_semantics |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_noncontiguous  |      1 |      0 |       0 |        1 |
| tests/test_fake_quantize_per_channel_affine_cachemask_backward.py | test_fake_quantize_per_channel_affine_cachemask_backward_empty          |      1 |      0 |       0 |        1 |
| tests/test_fft.py                                                 | test_fft                                                                |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                | test_fix_                                                               |      1 |      0 |       0 |        1 |
| tests/test_fix_.py                                                | test_fix__byte                                                          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor_noncontiguous_and_special_values         |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_scalar                                          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_scalar_tensor                                          |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor_out                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_scalar_out                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_scalar_tensor_out                                      |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_tensor_tensor_out_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_float_power.py                                         | test_float_power_out_rejects_non_double_output                          |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                               | test_fmod_                                                              |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                               | test_fmod__byte                                                         |      1 |      0 |       0 |        1 |
| tests/test_fmod_.py                                               | test_fmod__byte_tensor                                                  |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_operator_markers_are_declared                                      |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_float                                       |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_int                                         |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_bool                                        |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_complex                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_rejects_unsupported_dtype                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_list_lengths                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_mixed_shapes                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_empty_and_zero_dim                          |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_mixed_dtypes                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_layouts                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace                                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace_writes_through_views                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace_rejects_overlap                     |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_inplace_rejects_promotion                   |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_error_parity                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_out_overload                                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_registration_is_live                                 |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_launch_count_is_independent_of_list_length           |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_launch_count_scales_with_dtype_groups                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_foreach_unary_launch_count_with_heterogeneous_numel                |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_unary_complex_large                               |      1 |      0 |       0 |        1 |
| tests/test_foreach_unary.py                                       | test_accuracy_foreach_abs_complex_large                                 |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm                                                     |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_zero_size                                           |      1 |      0 |       0 |        1 |
| tests/test_frobenius_norm.py                                      | test_frobenius_norm_duplicate_dim                                       |      1 |      0 |       0 |        1 |
| tests/test_fused_add_rms_norm.py                                  | test_fused_add_rms_norm                                                 |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy                                                     |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_int                                                 |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_noncontiguous                                       |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_out                                                 |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_high_rank                                           |      1 |      0 |       0 |        1 |
| tests/test_fw_primal_copy.py                                      | test_fw_primal_copy_out_high_rank                                       |      1 |      0 |       0 |        1 |
| tests/test_geglu.py                                               | test_geglu                                                              |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                             | test_glu_jvp                                                            |      1 |      0 |       0 |        1 |
| tests/test_glu_jvp.py                                             | test_glu_jvp_non_contiguous                                             |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward                                           |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_accuracy_grid_sampler_2d_backward_grad_input_only                  |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_accuracy_grid_sampler_2d_backward_grad_grid_only                   |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_out_of_range_grid                         |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_bicubic_raises                            |      1 |      0 |       0 |        1 |
| tests/test_grid_sampler_2d_backward.py                            | test_grid_sampler_2d_backward_reflection_boundaries                     |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                 | test_gru                                                                |      1 |      0 |       0 |        1 |
| tests/test_gru.py                                                 | test_gru_data                                                           |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                          | test_hardshrink                                                         |      1 |      0 |       0 |        1 |
| tests/test_hardshrink.py                                          | test_hardshrink_out                                                     |      1 |      0 |       0 |        1 |
| tests/test_hardtanh_backward.py                                   | test_hardtanh_backward                                                  |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct                                          |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_range                               |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_weight                              |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bin_ct_with_density                             |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bins_tensor                                     |      1 |      0 |       0 |        1 |
| tests/test_histogram.py                                           | test_accuracy_histogram_bins_tensor_nonuniform                          |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                               | test_hypot                                                              |      1 |      0 |       0 |        1 |
| tests/test_hypot.py                                               | test_hypot_out                                                          |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                            | test_special_gammaincc                                                  |      1 |      0 |       0 |        1 |
| tests/test_igammac_.py                                            | test_igammac_                                                           |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_scalar                                                  |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_scalar_                                                 |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_tensor_value                                            |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_duplicate_index                                         |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_large_row_fill                                          |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_grid_stride                                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_noncontiguous                                           |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_noncontiguous_int32_inplace                             |      1 |      0 |       0 |        1 |
| tests/test_index_fill.py                                          | test_index_fill_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy                                                       |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy_empty                                                 |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test_indices_copy_out                                                   |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy                                                      |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_empty                                                |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_out                                                  |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_out_noncontiguous_out                                |      1 |      0 |       0 |        1 |
| tests/test_indices_copy.py                                        | test__indices_copy_noncoo_layout_raises_not_implemented                 |      1 |      0 |       0 |        1 |
| tests/test_ior_scalar.py                                          | test_ior_scalar                                                         |      1 |      0 |       0 |        1 |
| tests/test_isfinite.py                                            | test_isfinite                                                           |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                                | test_ixor                                                               |      1 |      0 |       0 |        1 |
| tests/test_ixor.py                                                | test_ixor_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm                                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm                                                         |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_fp32_affine                                             |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm_statistics                                       |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_statistics_dtype_matches_aten                           |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward                                                |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_large_m                                        |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_output_mask                                    |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_from_forward                                   |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm_fp32_statistics                                  |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_nvidia_paths                                            |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_fp32_affine_noncontiguous                               |      1 |      0 |       0 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_empty_rows                                              |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp                                                               |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_                                                              |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_scalar                                                        |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_scalar_                                                       |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_tensor_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_lerp.py                                                | test_lerp_scalar_backward                                               |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_requires_explicit_opt_in                            |      1 |      0 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_unsupported_triton_uses_generic_binding                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                          | test_linalg_eig                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_eig.py                                          | test_linalg_eig_batched                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_ldl_factor.py                                   | test_linalg_ldl_factor                                                  |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve                                                    |      1 |      0 |       0 |        1 |
| tests/test_linalg_lu_solve.py                                     | test_linalg_lu_solve_batched                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot                                          |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot_out                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_accuracy_linalg_multi_dot_out_noncontiguous                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_multi_dot.py                                    | test_error_linalg_multi_dot_requires_two_tensors                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_lower_left                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_upper_left                                                         |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_right                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_unitriangular                                                      |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_batched                                                            |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_batched_multiblock                                                 |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_grid_above_core_count                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_linalg_solve_triangular_out                                        |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_residual_f64                                                       |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_empty                                                              |      1 |      0 |       0 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_large_n_f64                                                        |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward                                                    |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_input_only                                    |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_weight_only                                   |      1 |      0 |       0 |        1 |
| tests/test_linear_backward.py                                     | test_linear_backward_grad_bias_only                                     |      1 |      0 |       0 |        1 |
| tests/test_log_normal_.py                                         | test_log_normal_                                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_positive_definite                                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_batch                                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4                                        |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4_nonfinite                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4_stable_lu                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_fp64_large_batch_4x4_pathological                           |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_negative_and_singular                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_tiny_nonzero_pivots                                         |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_noncontiguous_and_exported_api                              |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_empty                                                       |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_rejects_complex                                             |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_rejects_autograd                                            |      1 |      0 |       0 |        1 |
| tests/test_logdet.py                                              | test_logdet_errors                                                      |      1 |      0 |       0 |        1 |
| tests/test_logspace.py                                            | test_logspace                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve                                                           |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_batch                                                     |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_broadcast                                                 |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_out                                                       |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_non_contiguous                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_out_non_contiguous                                        |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_dtype_mismatch                                            |      1 |      0 |       0 |        1 |
| tests/test_lu_solve.py                                            | test_lu_solve_pivots_dtype                                              |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                 | test_margin_ranking_loss                                                |      1 |      0 |       0 |        1 |
| tests/test_margin_ranking_loss.py                                 | test_margin_ranking_loss_backward                                       |      1 |      0 |       0 |        1 |
| tests/test_masked_softmax_backward.py                             | test_masked_softmax_backward                                            |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max                                                                |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_propagates_nan                                                 |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_uncontiguous                                                   |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_dim                                                            |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_dim_big_shape                                                  |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_full_reduction                                        |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_full_reduction_ties                                   |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_dim                                                   |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_dim_ties                                              |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_dim_nan                                               |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_full_reduction_nan                                    |      1 |      0 |       0 |        1 |
| tests/test_max.py                                                 | test_max_backward_autograd_dispatch                                     |      1 |      0 |       0 |        1 |
| tests/test_max_unpool3d.py                                        | test_max_unpool3d                                                       |      1 |      0 |       0 |        1 |
| tests/test_max_unpool3d.py                                        | test_max_unpool3d_backward                                              |      1 |      0 |       0 |        1 |
| tests/test_mixed_dtypes_linear.py                                 | test_mixed_dtypes_linear                                                |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis                                                           |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_int_dtype                                                 |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_intlist_overload                                          |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_identity                                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_result_aliases_input                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_non_contiguous_input                                      |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_empty_tensor                                              |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_autograd                                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_out_of_range                                              |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_destination_out_of_range                                  |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_length_mismatch                                           |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_repeated_axis                                             |      1 |      0 |       0 |        1 |
| tests/test_moveaxis.py                                            | test_moveaxis_0d_out_of_range                                           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_formula_matches_aten_cpu           |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_strided_grad_output                |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_odd_class_count                    |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_hinge_uses_input_dtype             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward                                    |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_target_patterns                    |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_noncontiguous                      |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_class_count                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_extra_reduction_values             |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_special_values                     |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_empty_batch                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_scalar_grad_output                 |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_half_dtypes                        |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_invalid_target_dtype               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_invalid_is_target_dtype            |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_invalid_target_shape               |      1 |      0 |       0 |        1 |
| tests/test_multilabel_margin_loss_backward.py                     | test_multilabel_margin_loss_backward_invalid_reduction                  |      1 |      0 |       0 |        1 |
| tests/test_nan_to_num.py                                          | test_nan_to_num                                                         |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy                                                        |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_negative_start                                         |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_full_slice                                             |      1 |      0 |       0 |        1 |
| tests/test_narrow_copy.py                                         | test_narrow_copy_1d                                                     |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention                                        |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention_self_attention                         |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention_no_weights                             |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention_no_average                             |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention_src_mask                               |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention_key_padding_mask                       |      1 |      0 |       0 |        1 |
| tests/test_native_multi_head_attention.py                         | test_native_multi_head_attention_generic_mask                           |      1 |      0 |       0 |        1 |
| tests/test_negative_.py                                           | test_negative_                                                          |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                | test_nested_tensor_from_mask_left_aligned                               |      1 |      0 |       0 |        1 |
| tests/test_nested_tensor_from_mask_left_aligned.py                | test_nested_tensor_from_mask_left_aligned_edge                          |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                        | test_nested_view_from_buffer_copy                                       |      1 |      0 |       0 |        1 |
| tests/test_nested_view_from_buffer_copy.py                        | test_nested_view_from_buffer_copy_oversized_tail                        |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_                                                         |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_zero_boundary                                            |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_nan                                                      |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_inf                                                      |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_finfo_extremes                                           |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_scalar_y                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_scalar_x                                                 |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_scalar_nan_y                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_scalar_inf_y                                             |      1 |      0 |       0 |        1 |
| tests/test_nextafter_.py                                          | test_nextafter_rejects_expanding_self_                                  |      1 |      0 |       0 |        1 |
| tests/flagtune/test_status.py                                     | test_model_loaded_once_per_version                                      |      0 |      0 |       1 |        1 |
| tests/flagtune/test_status.py                                     | test_proposer_cache_separates_outer_package_versions                    |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                   | test_beam_search_score                                                  |      0 |      0 |       1 |        1 |
| tests/test_beam_search_score.py                                   | test_beam_search_score_                                                 |      0 |      0 |       1 |        1 |
| tests/test_compute_linear_combination.py                          | test_compute_linear_combination_fp8                                     |      0 |      0 |       1 |        1 |
| tests/test_cudnn_batch_norm_backward.py                           | test_cudnn_batch_norm_backward                                          |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_hygon_alignment                             |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_legacy_ascend_empty_table_invalid           |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_legacy_ascend_sparse_zero_dim_prefix        |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_iluvatar_max                                |      0 |      0 |       1 |        1 |
| tests/test_embedding_bag_backward.py                              | test_embedding_bag_backward_iluvatar_masked_indices                     |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_native_layer_norm_mthreads_outlier_mean                            |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_backward_mthreads_vendor_dispatch                       |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_contract                                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_strides                                                  |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_special_values                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_real_shape                                               |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_errors                                                   |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_exact_segments                                           |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_core_shapes                                              |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layernorm_large_normalized_extents                                 |      0 |      0 |       1 |        1 |
| tests/test_layer_norm.py                                          | test_layer_norm_saved_statistics_backward                               |      0 |      0 |       1 |        1 |
| tests/test_linalg_solve_triangular.py                             | test_no_tle_fallback                                                    |      0 |      0 |       1 |        1 |
| tests/test_max.py                                                 | test_max_all_neg_inf                                                    |      0 |      0 |       1 |        1 |
| tests/test_max.py                                                 | test_max_int                                                            |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                        | test_index_put_large_paged_stride_and_graph                             |      0 |      0 |       1 |        1 |
| tests/test_metax_index_put_large_stride.py                        | test_index_put_transposed_and_accumulate                                |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                          | test_nan_to_num_hygon_special_values                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                          | test_nan_to_num_hygon_storage_offset                                    |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                          | test_nan_to_num_hygon_fallback                                          |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                          | test_nan_to_num_hygon_scalar_delegates                                  |      0 |      0 |       1 |        1 |
| tests/test_nan_to_num.py                                          | test_nan_to_num_hygon_metadata_delegates                                |      0 |      0 |       1 |        1 |
| tests/test_libentry_cached_binding.py                             | test_generic_and_cached_binding_agree                                   |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_current_tensors_and_unspecialized_values_are_not_frozen            |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_defaults_and_explicit_keyword_values_share_correct_plan            |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_unspecialized_integer_width_matches_generic                        |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_alignment_and_dtype_changes_do_not_reuse_wrong_entry               |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_preserves_backend_tensor_specialization             |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_custom_constexpr_uses_generic_fallback                             |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_hooks_receive_current_arguments                                    |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_replaced_kernel_cache_entry_refreshes_launch_constants             |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_launch_plan_does_not_retain_input_tensors                          |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_offline_benchmark_clear_also_releases_launch_plans                 |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_disabled_binding_does_not_enter_fast_path                          |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cold_launch_uses_generic_path                                      |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_cached_binding_preserves_custom_specialization_key                 |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_binding_plans_are_scoped_to_device                                 |      0 |      1 |       0 |        1 |
| tests/test_libentry_cached_binding.py                             | test_mode_change_clears_cached_binding_plans                            |      0 |      1 |       0 |        1 |
| TOTAL                                                             |                                                                         |    556 |     16 |      32 |      604 |
|                       filepath                       |                              function                              | passed | skipped | SUBTOTAL |
| ---------------------------------------------------- | ------------------------------------------------------------------ | -----: | ------: | -------: |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution                                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_kernel_size                        |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_padding_stride                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_default_stride                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_bias                               |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_out                                |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_noncontiguous                      |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_backward                           |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_special_values                     |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_unsupported_dtype                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_invalid_input_shape                |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_invalid_weight_shape               |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_negative_padding                   |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_negative_stride                    |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_non_tensor_weight                  |      1 |       0 |        1 |
| tests/test_nnpack_spatial_convolution.py             | test_nnpack_spatial_convolution_nonsquare_kernel                   |      1 |       0 |        1 |
| tests/test_normal.py                                 | test_normal_                                                       |      1 |       0 |        1 |
| tests/test_normal.py                                 | test_normal_float_float_                                           |      1 |       0 |        1 |
| tests/test_normal.py                                 | test_normal_float_tensor                                           |      1 |       0 |        1 |
| tests/test_normal.py                                 | test_normal_tensor_float                                           |      1 |       0 |        1 |
| tests/test_normal.py                                 | test_normal_honors_generator                                       |      1 |       0 |        1 |
| tests/test_normal.py                                 | test_normal_tensor_tensor                                          |      1 |       0 |        1 |
| tests/test_one_hot.py                                | test_one_hot                                                       |      1 |       0 |        1 |
| tests/test_one_hot.py                                | test_one_hot_inference_mode                                        |      1 |       0 |        1 |
| tests/test_outplace_fused_experts.py                 | test_outplace_fused_experts_accuracy                               |      1 |       0 |        1 |
| tests/test_outplace_fused_experts.py                 | test_outplace_fused_experts_does_not_modify_input                  |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                      | test_pairwise_distance_accuracy                                    |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                      | test_pairwise_distance_broadcast                                   |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                      | test_pairwise_distance_ndim3plus                                   |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                      | test_pairwise_distance_broadcast_ndim3plus                         |      1 |       0 |        1 |
| tests/test_pairwise_distance.py                      | test_pairwise_distance_fp64                                        |      1 |       0 |        1 |
| tests/test_pin_memory.py                             | test_pin_memory                                                    |      1 |       0 |        1 |
| tests/test_pin_memory.py                             | test_pin_memory_registered_on_composite_key                        |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss                                     |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss_broadcast_noncontiguous             |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss_empty                               |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_accuracy_poisson_nll_loss_boundary                            |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_mixed_dtype_promotion                        |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_mixed_dtype_exceptions                       |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_bool_input_nonlog_rejected                   |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_complex                                      |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_complex_target_full_rejected                 |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_invalid_broadcast                            |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_special_eps                                  |      1 |       0 |        1 |
| tests/test_poisson_nll_loss.py                       | test_poisson_nll_loss_reduction_boundary                           |      1 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward                                         |      1 |       0 |        1 |
| tests/test_prelu_kernel_backward.py                  | test_prelu_kernel_backward_per_channel                             |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel                                          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_last_axis                                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_extremes                                 |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_tie_cases                                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_round_trip                               |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_float_zero_points                        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_float_zero_points_tie_cases              |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_float_zero_points_qscheme_differs        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_out                                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_out_matches_aten_out                     |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_out_rejects_wrong_dtype                  |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_out_noncontiguous                        |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_non_float_input                  |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_float_zero_point_non_float_input |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_bad_axis                         |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_cpu_qparams                      |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_multi_dim_qparams                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_short_qparams                    |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_integer_scales                   |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_unsupported_dtype                |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_rejects_out_of_range_zero_point          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_zero_point_error_matches_native          |      1 |       0 |        1 |
| tests/test_quantize_per_channel.py                   | test_quantize_per_channel_accepts_valid_zero_points                |      1 |       0 |        1 |
| tests/test_rad2deg.py                                | test_rad2deg                                                       |      1 |       0 |        1 |
| tests/test_rad2deg.py                                | test_rad2deg_                                                      |      1 |       0 |        1 |
| tests/test_rad2deg.py                                | test_rad2deg_backward                                              |      1 |       0 |        1 |
| tests/test_rad2deg.py                                | test_rad2deg_backward_functional                                   |      1 |       0 |        1 |
| tests/test_rad2deg.py                                | test_rad2deg_backward_noncontiguous                                |      1 |       0 |        1 |
| tests/test_rad2deg.py                                | test_rad2deg_backward_single_kernel                                |      1 |       0 |        1 |
| tests/test_range.py                                  | test_range                                                         |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py              | test_reflection_pad2d_backward                                     |      1 |       0 |        1 |
| tests/test_reflection_pad2d_backward.py              | test_reflection_pad2d_backward_3d                                  |      1 |       0 |        1 |
| tests/test_remainder_nonfinite.py                    | test_remainder_nonfinite_contract                                  |      1 |       0 |        1 |
| tests/test_remainder_nonfinite.py                    | test_remainder_integer_controls                                    |      1 |       0 |        1 |
| tests/test_remainder_nonfinite.py                    | test_remainder_empty_contract                                      |      1 |       0 |        1 |
| tests/test_replication_pad2d_backward.py             | test_replication_pad2d_backward                                    |      1 |       0 |        1 |
| tests/test_replication_pad2d_backward.py             | test_replication_pad2d_backward_grad_input                         |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as                                                     |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as_                                                    |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as_mismatched_numel                                    |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as_non_broadcastable                                   |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as__non_broadcastable                                  |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as_empty                                               |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as_non_contiguous                                      |      1 |       0 |        1 |
| tests/test_resize_as.py                              | test_resize_as_non_contiguous_template                             |      1 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu                                                      |      1 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu_direct_wrapper                                       |      1 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu_direct_backward                                      |      1 |       0 |        1 |
| tests/test_rnn_relu.py                               | test_rnn_relu_large_hidden                                         |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_csc                                          |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_bsc                                          |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_batched                                      |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_wrong_layout                                 |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out                                          |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out_non_contiguous                           |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out_resize                                   |      1 |       0 |        1 |
| tests/test_row_indices_copy.py                       | test_row_indices_copy_out_dtype_mismatch_raises                    |      1 |       0 |        1 |
| tests/test_rshift.py                                 | test_rshift_tensor                                                 |      1 |       0 |        1 |
| tests/test_rshift.py                                 | test_rshift_scalar                                                 |      1 |       0 |        1 |
| tests/test_rshift.py                                 | test_rshift_output_overloads                                       |      1 |       0 |        1 |
| tests/test_scalar_tensor.py                          | test_scalar_tensor                                                 |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm                                             |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_fp8_core                                    |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_fp8_encodings                               |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_scale_before_output_cast                    |      1 |       0 |        1 |
| tests/test_scaled_grouped_mm.py                      | test_scaled_grouped_mm_reduction_addressing                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths                                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets                                        |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths                               |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_lengths_out                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_offsets_out                                    |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_lengths_out                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets_out                           |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_backward_offsets                               |      1 |       0 |        1 |
| tests/test_segment_reduce.py                         | test_segment_reduce_indices_unsupported                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_normal                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_c_contiguous_stride_with_zero_size                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_normal                                    |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_f_contiguous_stride_with_zero_size                            |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_normal                                         |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_ordered_stride_with_zero_size                                 |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_stride_order                                                  |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape_empty                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape1                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_shape2                                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride_empty                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride1                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_the_same_stride2                                          |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous_empty                                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_all_c_contiguous1                                             |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_tile_size                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_heuristics_for_num_warps                                      |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_contiguous                                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_transposed_is_not_viewable                     |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_keeps_transposed_layout                        |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_unit_dims_any_stride                           |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_scalar_and_empty                               |      1 |       0 |        1 |
| tests/test_shape_utils.py                            | test_compute_stride_matches_torch_view                             |      1 |       0 |        1 |
| tests/test_sinc.py                                   | test_sinc                                                          |      1 |       0 |        1 |
| tests/test_sinc.py                                   | test_sinc_                                                         |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward                                          |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_dispatches_to_gems                       |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_output_mask_combinations                 |      1 |       0 |        1 |
| tests/test_slow_conv2d_backward.py                   | test_slow_conv2d_backward_float64_exact                            |      1 |       0 |        1 |
| tests/test_sobol_engine_ff_.py                       | test_sobol_engine_ff_                                              |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_vjp                                                           |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_softshrink_boundaries                                         |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_mixed_dtype_contract                                 |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_integral_promotion                                   |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_scalar_precision                                     |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_registered_forward_backward                                   |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_registered_backward_schema                                    |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_out_partial_overlap                                           |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_pointwise_autograd                                            |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_native_out                                                    |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe                                      |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_dtype                                |      1 |       0 |        1 |
| tests/test_sparse_bsc_tensor_unsafe.py               | test_sparse_bsc_tensor_unsafe_skips_index_validation               |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_explicit_size                               |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_infer_size                                  |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_infer_size_trailing_empty_rows              |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_aliases_values                              |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_rejects_dtype_mismatch                      |      1 |       0 |        1 |
| tests/test_sparse_csc_tensor.py                      | test_sparse_csc_tensor_roundtrip_to_csr                            |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm                                                     |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce                                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_dense_noncontiguous                                 |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_dense_sparse                                |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_rejects_shape_mismatch                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_non_csr                              |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_sparse_mm_reduce_rejects_unknown_reduce                       |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_dispatch_reaches_gems_impl                                    |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_cpu_inputs_fall_back_without_recursing                        |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_requires_grad_rejected                                        |      1 |       0 |        1 |
| tests/test_sparse_mm.py                              | test_reduce_against_aten_cpu                                       |      1 |       0 |        1 |
| tests/test_sparse_semi_structured_mm.py              | test_sparse_semi_structured_mm                                     |      1 |       0 |        1 |
| tests/test_special_bessel_y0.py                      | test_special_bessel_y0                                             |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_special_erfc                                                  |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_special_erfc_small_int                                        |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc                                                          |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_                                                         |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_byte                                                     |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_int_rejects_inplace                                      |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_value_ranges                                             |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_params                                                   |      1 |       0 |        1 |
| tests/test_special_erfc.py                           | test_erfc_broadcast                                                |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py          | test_special_hermite_polynomial_he                                 |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py          | test_special_hermite_polynomial_he_scalar_x                        |      1 |       0 |        1 |
| tests/test_special_hermite_polynomial_he.py          | test_special_hermite_polynomial_he_scalar_scalar                   |      1 |       0 |        1 |
| tests/test_special_log_ndtr.py                       | test_special_log_ndtr                                              |      1 |       0 |        1 |
| tests/test_special_ndtr.py                           | test_special_ndtr                                                  |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v                        |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_scalar_n               |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_out_of_range_tensor    |      1 |       0 |        1 |
| tests/test_special_shifted_chebyshev_polynomial_v.py | test_special_shifted_chebyshev_polynomial_v_out_of_range_scalar    |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy                                           |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_noncontiguous_input                       |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_strided_input                             |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_high_rank_noncontiguous                   |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_broadcast_input                           |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_storage_offset                            |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_independent_storage                       |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_tail_chunk                                |      1 |       0 |        1 |
| tests/test_split_copy.py                             | test_accuracy_split_copy_error_paths                               |      1 |       0 |        1 |
| tests/test_squeeze_copy.py                           | test_squeeze_copy                                                  |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_unsupported_shell_input_dtype                            |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_finite_extremes                                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_window_promotes_low_precision_input                      |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft                                                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center                                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_torch_dispatch                                           |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_real_output_and_complex_window_promotion                 |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_gradients                                                |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_padding_and_promotion_gradients                          |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_signal_gradients                                   |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_lazy_views                                               |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_chunked_forward_and_backward                             |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_nonfinite                                                |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_nonfinite_window_support                                 |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_batch_or_signal_follows_native                     |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_invalid_inputs                                           |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_rejects_explicit_align                            |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_default_align_odd_window_native_boundary                 |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_fused_complex_window_gradients                           |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_fused_complex_window_gradients                    |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_empty_batch_gradients                                    |      1 |       0 |        1 |
| tests/test_stft.py                                   | test_stft_center_empty_batch_gradients                             |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims                                                      |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_negative_dims                                        |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_non_contiguous                                       |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_scalar_and_empty                                     |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_storage_offset_preserved                             |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_shares_storage                                       |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_autograd                                             |      1 |       0 |        1 |
| tests/test_swapdims.py                               | test_swapdims_invalid_dims                                         |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh                                                          |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_                                                         |      1 |       0 |        1 |
| tests/test_tanh.py                                   | test_tanh_backward                                                 |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward                                  |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_noncontiguous                    |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_empty                            |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_invalid_workspace                |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_out                              |      1 |       0 |        1 |
| tests/test_thnn_fused_gru_cell_backward.py           | test_thnn_fused_gru_cell_backward_out_resize                       |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_dense_layout                                |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_cross_dtype_cast                            |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_ignores_input_metadata                      |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_grad_view                                   |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_cast_boundaries                             |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_special_values                              |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_backward                                    |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_input                                |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_uncoalesced                          |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_empty_domain                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_sparse_compressed                           |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_masked_grad_integer                         |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_masked_grad_dense_input                     |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_rejects_non_tensor_grad                     |      1 |       0 |        1 |
| tests/test_to_dense_backward.py                      | test_to_dense_backward_rejects_invalid_masked_grad                 |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_complex                               |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy                                       |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_scalar                                |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_non_contiguous                        |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_same_dim_does_not_alias               |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_transpose_copy_invalid_dims                                   |      1 |       0 |        1 |
| tests/test_transpose_copy.py                         | test_accuracy_transpose_copy_float8                                |      1 |       0 |        1 |
| tests/test_triton_lang_helper.py                     | test_patch_missing_nearbyint_uses_rint                             |      1 |       0 |        1 |
| tests/test_unfold_backward.py                        | test_unfold_backward                                               |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_int                                    |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_float                                  |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_edge                                   |      1 |       0 |        1 |
| tests/test_unique_dim_consecutive.py                 | test_unique_dim_consecutive_wide_rows                              |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward                                   |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_grad_input                        |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_layout                            |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_impulse                           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_resize                            |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_invalid                           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_out_error                         |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_deterministic                     |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_nonfinite_cpu_reference           |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_fp64_opmath                       |      1 |       0 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_extreme_positive_scale            |      1 |       0 |        1 |
| tests/test_upsample_nearest1d.py                     | test_upsample_nearest1d                                            |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py               | test_upsample_nearest_exact2d                                      |      1 |       0 |        1 |
| tests/test_upsample_nearest_exact2d.py               | test_upsample_nearest_exact2d_out                                  |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args                               |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_invalid_metadata              |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_invalid_indices               |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_blocks_and_long_rows          |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_metadata_parity               |      1 |       0 |        1 |
| tests/test_validate_sparse_bsr_tensor_args.py        | test_validate_sparse_bsr_tensor_args_dispatch                      |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander                                                        |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_non_contiguous                                         |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int                                                    |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_int64_large                                            |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_values                                        |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_fp64                                                   |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_complex                                                |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_zero_n                                                 |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_negative_n                                             |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_invalid_rank                                           |      1 |       0 |        1 |
| tests/test_vander.py                                 | test_vander_output_dtype                                           |      1 |       0 |        1 |
| tests/test_view_copy.py                              | test_view_copy                                                     |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self                                                    |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar                                             |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_scalar_other                                       |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out                                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_self_out_cross_device                                   |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_strided_storage                       |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_boundaries                            |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_scalar                                |      1 |       0 |        1 |
| tests/test_where_self_out.py                         | test_where_invalid_broadcast_raises_runtime_error                  |      1 |       0 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like                                                    |      1 |       0 |        1 |
| tests/test_softshrink_backward.py                    | test_backward_input_device_guard                                   |      0 |       1 |        1 |
| tests/test_special_erfc.py                           | test_special_erfc_float8                                           |      0 |       1 |        1 |
| tests/test_stft.py                                   | test_stft_ascend_complex_half_promotion                            |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_iluvatar_fp64_rejected            |      0 |       1 |        1 |
| tests/test_upsample_bicubic2d_backward.py            | test_upsample_bicubic2d_backward_bfloat16_scalar_rounding          |      0 |       1 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_overlapping_output_rejected           |      0 |       1 |        1 |
| tests/test_where_self_out.py                         | test_where_uniform_condition_graph_reloads_inputs                  |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_launch_core_dim_limit                              |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_factory_capped_grid_exact                          |      0 |       1 |        1 |
| tests/test_zeros_like.py                             | test_zeros_like_ascend_review_options                              |      0 |       1 |        1 |
| TOTAL                                                |                                                                    |    321 |      10 |      331 |
